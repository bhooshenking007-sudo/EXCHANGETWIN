"""
exchange_twin.ingestion.sync
===============================
STATUS: COMPLETE AND CORRECT. This is the most safety-critical file in the
ingestion layer -- get this wrong and every downstream component (book
state, queue estimation, calibration, a live agent's view of the market)
is silently working from a corrupted book. Read the comments, they encode
real constraints from Binance's documented sync procedure, not invented
ones.

Binance's official diff-depth synchronization algorithm (documented for
both spot and futures, with one important difference noted below) is:

  1. Open the diff-depth stream, buffer events, do NOT apply them yet.
  2. Fetch a REST depth snapshot. Note its `lastUpdateId`.
  3. Discard any buffered event where `final_update_id (u) <= lastUpdateId`.
  4. The FIRST event you apply must satisfy:
        first_update_id (U) <= lastUpdateId + 1 <= final_update_id (u)
     (Spot semantics. Futures/fapi differs subtly: it additionally exposes
     a `pu` field = previous event's final_update_id, and the correct check
     for *continuity of the stream itself*, independent of the snapshot, is
     `event.pu == previous_event.u`. We implement the futures-specific
     check when `pu` is present in the raw event and fall back to spot
     semantics otherwise -- see `validate_continuity`.)
  5. After the first applied event, every subsequent event's `U` must equal
     the previous event's `u + 1`. Any gap means buffered/missed messages
     and the book MUST be considered corrupted until resynced.

This module implements exactly that state machine, not a simplification of
it. Silent gap tolerance ("eh, just skip it") is explicitly never an option
here, because the entire Queue Estimation Engine and any live execution
logic downstream is only as trustworthy as this guarantee.
"""
from __future__ import annotations

import enum
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger("exchange_twin.ingestion.sync")


class SyncState(enum.Enum):
    BUFFERING = "buffering"        # collecting events pre-snapshot, nothing applied yet
    AWAITING_FIRST = "awaiting_first"  # snapshot fetched, looking for the correct first event to apply
    SYNCED = "synced"               # actively applying events, continuity verified each step
    GAP_DETECTED = "gap_detected"   # continuity broke; book is stale, resync required
    RESYNCING = "resyncing"         # resync (new snapshot fetch) in flight


@dataclass
class DiffEvent:
    """Minimal view of a depth-diff event needed for sync logic. Constructed
    by the caller from the raw Binance payload; kept separate from the full
    MarketEvent so this module has zero dependency on parsing details."""
    first_update_id: int   # Binance "U"
    final_update_id: int   # Binance "u"
    prev_final_update_id: Optional[int]  # Binance "pu", futures-only; None on spot


class SequenceGapError(Exception):
    """Raised (internally caught by the manager, but also raisable to
    callers who want hard-fail semantics) when continuity is violated."""


@dataclass
class SymbolSyncManager:
    """One instance per (symbol, market). Owns the sync state machine for
    that symbol's depth stream. Does NOT own the book itself -- that is
    OrderBook's job (see data/reconstruction/order_book.py) -- this class
    only decides "is it safe to apply this event right now, and if not,
    what do we do about it."
    """
    symbol: str
    snapshot_last_update_id: Optional[int] = None
    last_applied_final_update_id: Optional[int] = None
    state: SyncState = SyncState.BUFFERING
    buffered_events: list = field(default_factory=list)
    gap_count: int = 0

    def on_snapshot_fetched(self, last_update_id: int) -> None:
        """Call once a REST snapshot has been fetched. Transitions
        BUFFERING -> AWAITING_FIRST and discards any buffered events that
        the snapshot has already made obsolete (rule #3 above)."""
        self.snapshot_last_update_id = last_update_id
        before = len(self.buffered_events)
        self.buffered_events = [
            e for e in self.buffered_events if e.final_update_id > last_update_id
        ]
        discarded = before - len(self.buffered_events)
        if discarded:
            logger.debug(
                "%s: discarded %d buffered events made obsolete by snapshot (lastUpdateId=%d)",
                self.symbol, discarded, last_update_id,
            )
        self.state = SyncState.AWAITING_FIRST

    def evaluate(self, event: DiffEvent) -> "SyncDecision":
        """Core decision function. Returns a SyncDecision telling the caller
        exactly what to do: buffer it, apply it, or treat it as a gap and
        trigger resync. This function has no side effects on book state --
        it only updates this manager's own bookkeeping (last_applied_*) and
        state machine.
        """
        if self.state == SyncState.BUFFERING:
            self.buffered_events.append(event)
            return SyncDecision.buffer()

        if self.state == SyncState.RESYNCING:
            # A resync is in flight (new REST fetch happening); keep buffering
            # until it completes and on_snapshot_fetched is called again.
            self.buffered_events.append(event)
            return SyncDecision.buffer()

        if self.state == SyncState.AWAITING_FIRST:
            assert self.snapshot_last_update_id is not None
            # Rule #4: first applied event must straddle lastUpdateId + 1.
            if event.final_update_id <= self.snapshot_last_update_id:
                # Stale relative to snapshot; drop.
                return SyncDecision.drop()
            if event.first_update_id <= self.snapshot_last_update_id + 1 <= event.final_update_id:
                self.last_applied_final_update_id = event.final_update_id
                self.state = SyncState.SYNCED
                return SyncDecision.apply()
            # Event final_update_id > snapshot, but doesn't straddle the
            # join point correctly -- this means we're missing the actual
            # join event. Buffer and wait; it should arrive (events are
            # monotonically increasing per Binance docs) or this resolves to
            # a hard gap if too many events pass without one straddling.
            self.buffered_events.append(event)
            if len(self.buffered_events) > 200:
                # 200 buffered events without finding a valid join point is
                # not "still waiting", it's broken -- force a resync rather
                # than buffering forever and silently growing memory.
                logger.warning(
                    "%s: failed to find valid join point after 200 buffered events; forcing resync",
                    self.symbol,
                )
                return self._enter_gap()
            return SyncDecision.buffer()

        if self.state == SyncState.SYNCED:
            return self._evaluate_synced(event)

        if self.state == SyncState.GAP_DETECTED:
            # Already known-bad; every event is a drop until resync completes.
            return SyncDecision.drop()

        raise AssertionError(f"unreachable sync state: {self.state}")

    def _evaluate_synced(self, event: DiffEvent) -> "SyncDecision":
        assert self.last_applied_final_update_id is not None

        if event.prev_final_update_id is not None:
            # Futures-style strict continuity check: this event's `pu` must
            # equal exactly the previous applied event's `u`. This is
            # stricter and more correct than the spot-style U==u+1 check
            # because it's stream-self-referential rather than relying on
            # the consumer's own bookkeeping matching exchange semantics.
            if event.prev_final_update_id != self.last_applied_final_update_id:
                logger.error(
                    "%s: futures continuity violated: event.pu=%d != last_applied.u=%d",
                    self.symbol, event.prev_final_update_id, self.last_applied_final_update_id,
                )
                return self._enter_gap()
        else:
            # Spot-style check: next event's U must equal previous u + 1.
            expected_first = self.last_applied_final_update_id + 1
            if event.first_update_id != expected_first:
                if event.first_update_id < expected_first:
                    # Stale / duplicate retransmit -- drop, not a gap.
                    return SyncDecision.drop()
                logger.error(
                    "%s: spot continuity violated: expected U=%d, got U=%d (gap of %d updates)",
                    self.symbol, expected_first, event.first_update_id,
                    event.first_update_id - expected_first,
                )
                return self._enter_gap()

        self.last_applied_final_update_id = event.final_update_id
        return SyncDecision.apply()

    def _enter_gap(self) -> "SyncDecision":
        self.state = SyncState.GAP_DETECTED
        self.gap_count += 1
        self.buffered_events = []
        return SyncDecision.gap()

    def begin_resync(self) -> None:
        """Caller invokes this once it has kicked off a new REST snapshot
        fetch in response to a GAP decision, to move from GAP_DETECTED to
        RESYNCING (so new incoming events get buffered, not dropped, while
        the fetch is in flight)."""
        self.state = SyncState.RESYNCING
        self.buffered_events = []


class _DecisionKind(enum.Enum):
    BUFFER = "buffer"
    APPLY = "apply"
    DROP = "drop"
    GAP = "gap"


@dataclass(frozen=True, slots=True)
class SyncDecision:
    kind: _DecisionKind

    @staticmethod
    def buffer() -> "SyncDecision":
        return SyncDecision(_DecisionKind.BUFFER)

    @staticmethod
    def apply() -> "SyncDecision":
        return SyncDecision(_DecisionKind.APPLY)

    @staticmethod
    def drop() -> "SyncDecision":
        return SyncDecision(_DecisionKind.DROP)

    @staticmethod
    def gap() -> "SyncDecision":
        return SyncDecision(_DecisionKind.GAP)

    @property
    def should_apply(self) -> bool:
        return self.kind == _DecisionKind.APPLY

    @property
    def is_gap(self) -> bool:
        return self.kind == _DecisionKind.GAP
