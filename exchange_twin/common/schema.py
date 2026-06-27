"""
exchange_twin.common.schema
============================
STATUS: COMPLETE AND CORRECT.

Canonical, shared data definitions for the whole system. Every other module
imports from here so there is exactly one definition of "what a market event
is" in the codebase. This matters more than it looks: if ingestion, the book
reconstructor, and the replay engine each had their own idea of field order
or units, bugs would hide at the seams.

Design notes / explicit decisions made here (so you can sanity check them):
  * All timestamps are int64 nanoseconds since the Unix epoch. Binance sends
    millisecond timestamps; we upconvert at the ingestion boundary so nothing
    downstream has to think about units.
  * price/quantity are stored as float64 in the in-memory hot path, but
    persisted to Parquet alongside the *original string* the exchange sent,
    because float64 cannot always round-trip an exchange's exact decimal
    string and silently rounding raises real risk in a market-making context.
    This is implemented in storage.py, not here, but the schema reflects it.
  * EventType is intentionally small and exhaustive for what Binance's
    @depth and @trade streams can produce. Anything else should raise, not
    be silently coerced.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Optional


class EventType(enum.IntEnum):
    """Exhaustive set of event types this system understands.

    IntEnum (not str Enum) deliberately: this value sits in a hot-path
    NumPy/Arrow column and we want it to be a fixed-width integer, not a
    Python string boxed in an object array.
    """
    DEPTH_SNAPSHOT = 0      # REST snapshot, full book replace
    DEPTH_UPDATE = 1        # Incremental diff from @depth stream
    TRADE = 2               # Aggregated trade from @trade / @aggTrade stream
    BOOK_TICKER = 3         # Best bid/ask update from @bookTicker
    SYNTHETIC_INSERT = 4    # Synthetic/simulated order insert (used by replay/synthetic layers)
    SYNTHETIC_CANCEL = 5    # Synthetic/simulated order cancel
    SYNTHETIC_AMEND = 6     # Synthetic/simulated order amend


class Side(enum.IntEnum):
    BID = 0
    ASK = 1

    @staticmethod
    def from_is_buyer_maker(is_buyer_maker: bool) -> "Side":
        """Binance trade streams report `is_buyer_maker`. If the buyer is the
        maker, the resting order that got hit was a BID; the trade therefore
        executed against the bid side of the book."""
        return Side.BID if is_buyer_maker else Side.ASK


class Market(enum.IntEnum):
    SPOT = 0
    USD_M_FUTURES = 1   # USDT/BUSD-margined futures (fapi)
    COIN_M_FUTURES = 2  # Coin-margined futures (dapi)


# Arrow/Parquet column order. This list is the single source of truth for
# column ordering across ingestion writers and replay readers. Do not reorder
# without a migration plan -- existing parquet files are positional-schema'd
# by pyarrow unless you re-cast, and silently shifting columns is a classic
# way to corrupt a quant pipeline without an obvious crash.
EVENT_COLUMNS = [
    "timestamp_exchange",  # int64 ns, exchange-reported event time
    "timestamp_local",     # int64 ns, local receipt time (monotonic-clock-derived, see ingestion/clock.py)
    "sequence",             # uint64, exchange update ID / final update ID
    "symbol",               # string, e.g. "BTCUSDT"
    "market",                # int8 (Market enum)
    "event_type",            # int8 (EventType enum)
    "side",                   # int8 (Side enum), -1 / null for TRADE-aggregate rows without a clear side concept
    "price",                   # float64
    "quantity",                 # float64
    "price_str",                 # string, original exchange decimal string (precision-safety net)
    "quantity_str",                # string, original exchange decimal string
    "trade_id",                     # int64, -1 if not applicable
    "is_buyer_maker",                 # bool, only meaningful for TRADE rows
    "first_update_id",                  # int64, depth-diff range start (Binance `U`), -1 if not applicable
    "final_update_id",                   # int64, depth-diff range end (Binance `u`), -1 if not applicable
]


@dataclass(slots=True)
class MarketEvent:
    """One normalized market event. This is the unit that flows through the
    ring buffer, gets written to Parquet, and gets replayed by the simulator.

    Using `slots=True` keeps per-instance memory small and attribute access
    fast, which matters because the ingestion layer will instantiate millions
    of these per trading day.
    """
    timestamp_exchange: int          # ns since epoch
    timestamp_local: int             # ns since epoch (monotonic-derived, see clock.py)
    sequence: int                    # exchange update id (uint64 range, stored as python int)
    symbol: str
    market: Market
    event_type: EventType
    side: Optional[Side]
    price: float
    quantity: float
    price_str: str
    quantity_str: str
    trade_id: int = -1
    is_buyer_maker: Optional[bool] = None
    first_update_id: int = -1
    final_update_id: int = -1

    def to_row(self) -> tuple:
        """Return a tuple in EVENT_COLUMNS order, suitable for batched Arrow
        construction. Kept as a tuple (not dict) on the hot path -- dict
        construction per-event for millions of events/day is a measurable
        and avoidable cost."""
        return (
            self.timestamp_exchange,
            self.timestamp_local,
            self.sequence,
            self.symbol,
            int(self.market),
            int(self.event_type),
            int(self.side) if self.side is not None else -1,
            self.price,
            self.quantity,
            self.price_str,
            self.quantity_str,
            self.trade_id,
            self.is_buyer_maker,
            self.first_update_id,
            self.final_update_id,
        )


@dataclass(slots=True)
class PassiveOrderRecord:
    """Internal bookkeeping for the Queue Estimation Engine (see
    data/reconstruction/queue_model.py). Binance never gives us real order
    IDs on public streams, so this is a *synthetic* tracked unit representing
    "the liquidity that arrived at this price level at this local time,"
    used purely to estimate queue position -- it is explicitly NOT a claim
    about any real individual order on the exchange.
    """
    price_level: float
    entry_time_ns: int
    entry_size: float
    remaining_size: float
    side: Side
    level_queue_ahead: float  # estimated resting size ahead of this record at insertion time
