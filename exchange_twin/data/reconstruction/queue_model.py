"""
exchange_twin.data.reconstruction.queue_model
=================================================
STATUS: IMPLEMENTED, BUT READ THIS BEFORE TRUSTING IT FOR LIVE DECISIONS.

Binance's public market data streams do not expose individual order IDs or
true queue position (this is fundamentally an L2, not L3, feed -- you only
ever see aggregate size at a price level, never which orders make up that
size or in what order they arrived). Any "queue position" derived from L2
data is therefore an ESTIMATE built on modeling assumptions, not a
measurement. This file implements one well-established heuristic family
(size-proportional cancellation with FIFO-within-tracked-cohort), but you
should validate it against your own fill-rate data before relying on it for
sizing decisions in live market making, because the assumptions baked in
here (listed explicitly below) may not match the true matching engine
behavior for every symbol/regime.

THE MODEL:
  When our simulated/tracked order enters a price level at time t0 with
  level_queue_ahead = (aggregate size at that level just before insertion),
  we track its `remaining_size`. As the level's TOTAL size decreases due to
  trades and cancels (observed only in aggregate from the diff stream), we
  decrement `level_queue_ahead` using one of two competing, named
  assumptions:

  1. FIFO-trade-priority (default): incoming trades are assumed to consume
     queue strictly in time priority, i.e. against the resting size that
     arrived earliest at the level. This means OUR queue_ahead only
     decreases once all size that arrived strictly before us at this level
     has been consumed. This matches actual exchange matching logic for
     trades (Binance is price-time priority / FIFO per price level for
     spot and most futures contracts) -- this part is NOT a heuristic, it's
     how the matching engine documented behavior works.

  2. Size-proportional cancellation: cancellations are NOT visible
     individually on L2 -- you only see the level's aggregate size drop
     without a trade. We cannot know whether a cancel happened ahead of or
     behind our tracked order in the queue. The documented heuristic
     (used in academic market microstructure literature, e.g. queueing
     models in Cont/Stoikov/Talreja-style work) is to assume cancellations
     are drawn proportionally across ALL resting size at that level,
     ahead-of-us and behind-us alike. THIS IS THE EXPLICITLY ACKNOWLEDGED
     APPROXIMATION in this whole module -- it is reasonable, it is what the
     literature uses, but it is not exact, and you should treat any
     downstream Sharpe/fill-rate number that depends heavily on queue
     position estimates with appropriate skepticism until validated.
"""
from __future__ import annotations

from dataclasses import dataclass

from exchange_twin.common.schema import PassiveOrderRecord, Side


@dataclass
class QueueEstimate:
    order_id: str
    estimated_queue_ahead: float   # estimated resting size still ahead of us
    estimated_fill_probability_next_trade: float  # P(this trade fills at least part of us), given a trade of avg size hits this level


class QueueEstimationEngine:
    """Tracks queue position for a set of *our own* simulated/tracked
    passive orders at specific price levels, using the FIFO-trade +
    proportional-cancellation model described in the module docstring.

    One instance per (symbol, side) is the expected usage pattern, since
    queue dynamics are independent across price levels and sides.
    """

    def __init__(self) -> None:
        # order_id -> (PassiveOrderRecord, current total level size observed at last update)
        self._tracked: dict[str, tuple[PassiveOrderRecord, float]] = {}

    def register_order(self, order_id: str, record: PassiveOrderRecord, level_total_size_at_entry: float) -> None:
        """Begin tracking a new passive order. `level_total_size_at_entry`
        is the aggregate size at this price level immediately BEFORE our
        order is added (so record.level_queue_ahead should equal this
        value, by construction of the caller, but we store the level total
        separately since it includes our own order's contribution after
        insertion, which is what subsequent diff updates will report)."""
        self._tracked[order_id] = (record, level_total_size_at_entry)

    def on_trade_at_level(self, price_level: float, traded_size: float) -> list[str]:
        """A trade consumed `traded_size` at `price_level`. Apply FIFO
        trade-priority consumption: orders that entered earliest get
        consumed first, in full, before later orders are touched at all.
        Returns the list of order_ids that were fully or partially filled
        by this trade (so the caller can react, e.g. mark a position
        change for a simulated market-making agent).

        This deliberately operates across ALL tracked orders at this
        price_level, ordered by entry_time_ns ascending (true FIFO), not
        just one order at a time -- a single trade can walk through
        several of our tracked orders if they're all resting at the same
        price (e.g. multiple replenished quotes at the same level).
        """
        affected: list[str] = []
        candidates = [
            (oid, rec) for oid, (rec, _) in self._tracked.items()
            if rec.price_level == price_level and rec.remaining_size > 0
        ]
        candidates.sort(key=lambda pair: pair[1].entry_time_ns)

        remaining_trade_size = traded_size
        for oid, rec in candidates:
            if remaining_trade_size <= 0:
                break
            if rec.level_queue_ahead > 0:
                # Trade must first exhaust the queue ahead of this order
                # before touching this order's own size, under strict FIFO.
                consumed_from_ahead = min(remaining_trade_size, rec.level_queue_ahead)
                rec.level_queue_ahead -= consumed_from_ahead
                remaining_trade_size -= consumed_from_ahead
                if remaining_trade_size <= 0:
                    continue
            # Queue ahead (if any) is now exhausted; remaining trade size
            # eats into this order's own resting size.
            fill_amount = min(remaining_trade_size, rec.remaining_size)
            if fill_amount > 0:
                rec.remaining_size -= fill_amount
                remaining_trade_size -= fill_amount
                affected.append(oid)

        return affected

    def on_level_size_observed(self, price_level: float, new_total_level_size: float) -> None:
        """Called on every depth-diff update for a level we're tracking
        orders at. Detects size decreases NOT explained by a trade (i.e.
        cancellations, since on_trade_at_level already handled trade-driven
        decreases) and applies size-proportional reduction to
        `level_queue_ahead` for every tracked order at that level, per the
        explicitly-stated approximation in the module docstring.

        IMPORTANT ORDERING REQUIREMENT: callers must call
        on_trade_at_level() for any trade BEFORE calling this method with
        the post-trade level size, so that the residual delta this method
        sees reflects only the *cancellation* component, not double-counting
        the trade. This is the caller's responsibility; see
        OrderBookWithQueueTracking for a reference integration that gets
        this ordering right.
        """
        tracked_at_level = [
            (oid, rec, last_size) for oid, (rec, last_size) in self._tracked.items()
            if rec.price_level == price_level and rec.remaining_size > 0
        ]
        if not tracked_at_level:
            for oid, (rec, _) in list(self._tracked.items()):
                if rec.price_level == price_level:
                    self._tracked[oid] = (rec, new_total_level_size)
            return

        _, _, last_observed_total = tracked_at_level[0]
        delta = last_observed_total - new_total_level_size  # positive = size shrank
        if delta > 0:
            # Proportional shrink applied to (queue_ahead + our own remaining_size)
            # for every tracked order, capturing "a cancellation could have
            # come from anywhere in the level, including from ahead of us."
            if last_observed_total > 0:
                shrink_ratio = delta / last_observed_total
            else:
                shrink_ratio = 0.0
            for oid, rec, _ in tracked_at_level:
                rec.level_queue_ahead = max(0.0, rec.level_queue_ahead * (1.0 - shrink_ratio))

        for oid, rec, _ in tracked_at_level:
            self._tracked[oid] = (rec, new_total_level_size)

    def estimate(self, order_id: str, avg_trade_size_at_level: float) -> QueueEstimate:
        """Produce a point estimate of queue position and a rough fill
        probability for the next "average-sized" trade at this level. The
        fill-probability number is intentionally simple (a linear
        approximation, not a full distributional model) -- treat it as a
        coarse signal, and prefer the raw `estimated_queue_ahead` number
        plus your own historical trade-size distribution for anything that
        actually sizes a quoting decision.
        """
        rec, _ = self._tracked[order_id]
        if avg_trade_size_at_level <= 0:
            fill_prob = 0.0
        else:
            fill_prob = max(0.0, min(1.0, avg_trade_size_at_level / max(rec.level_queue_ahead, 1e-9)))
            if rec.level_queue_ahead <= 0:
                fill_prob = 1.0
        return QueueEstimate(
            order_id=order_id,
            estimated_queue_ahead=rec.level_queue_ahead,
            estimated_fill_probability_next_trade=fill_prob,
        )

    def remove_order(self, order_id: str) -> None:
        self._tracked.pop(order_id, None)
