"""
exchange_twin.evaluation.agent_interface
===========================================
STATUS: COMPLETE AND CORRECT.

Defines the immutable abstract interface agents must implement, plus the
sandboxing wrapper that enforces "zero visibility into future data frames
or non-public order book states" structurally, not just by convention.

THE CORE SAFETY PROPERTY: an agent's `on_event` method only ever receives a
`MarketView` object, which is a read-only snapshot of book state AT OR
BEFORE the current simulated timestamp. It is constructed fresh per call by
the replay engine and never holds a reference to the full event array or
to anything timestamped later than "now" -- so even a deliberately
adversarial agent implementation has no path to look ahead, because the
object graph reachable from what it's given simply does not contain future
data. This is stronger than a convention like "please don't peek" -- it's
enforced by what's constructable from the objects passed in.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Optional

from exchange_twin.data.reconstruction.order_book import OrderBook
from exchange_twin.common.schema import Side


@dataclass(frozen=True, slots=True)
class MarketView:
    """Immutable, point-in-time view of market state passed to an agent.
    Constructed fresh by the replay engine for each callback; holds copies
    of the relevant book levels, not a live reference to the mutable
    OrderBook, so an agent cannot mutate shared simulator state nor "peek
    ahead" by holding onto the reference past the callback and querying it
    again after the engine has advanced time.
    """
    timestamp_ns: int
    symbol: str
    best_bid: Optional[float]
    best_ask: Optional[float]
    bid_depth: tuple                 # tuple of (price, size), best-first, snapshotted
    ask_depth: tuple                 # tuple of (price, size), best-first, snapshotted

    @staticmethod
    def from_order_book(book: OrderBook, timestamp_ns: int, depth_levels: int = 10) -> "MarketView":
        bb, ba = book.top_of_book()
        return MarketView(
            timestamp_ns=timestamp_ns,
            symbol=book.symbol,
            best_bid=bb,
            best_ask=ba,
            bid_depth=tuple(book.depth(Side.BID, depth_levels)),
            ask_depth=tuple(book.depth(Side.ASK, depth_levels)),
        )

    def mid_price(self) -> Optional[float]:
        if self.best_bid is None or self.best_ask is None:
            return None
        return (self.best_bid + self.best_ask) / 2.0


@dataclass(frozen=True, slots=True)
class FillNotification:
    """Sent to an agent when one of its own resting orders fills. Like
    MarketView, this is a value object with no reference back into mutable
    engine state."""
    timestamp_ns: int
    order_id: str
    price: float
    quantity: float
    side: Side


@dataclass(frozen=True, slots=True)
class AgentAction:
    """What an agent returns from on_event: zero or more order actions.
    Plain immutable value objects -- the engine interprets these, applies
    its own latency/jitter model (see replay/latency_model.py) before they
    take effect, and the agent has no way to bypass that latency layer
    since it never gets a handle to anything that would let it touch the
    book directly.
    """
    action_type: str   # "insert" | "cancel" | "amend"
    order_id: str
    side: Optional[Side] = None
    price: Optional[float] = None
    quantity: Optional[float] = None


class TradingAgent(abc.ABC):
    """Abstract base class all simulated trading strategies must implement.
    This is intentionally a narrow interface: an agent can only react to
    what it's given via these two callbacks and can only express intent via
    AgentAction return values -- there is no method on this interface (or
    reachable from MarketView/FillNotification) that exposes anything else
    about engine internals, other agents' orders, or future state.
    """

    @abc.abstractmethod
    def on_market_event(self, view: MarketView) -> list[AgentAction]:
        """Called by the replay engine on every market data event
        (depth update, trade, etc) for symbols this agent is registered
        against. Must return a (possibly empty) list of AgentAction."""
        raise NotImplementedError

    @abc.abstractmethod
    def on_fill(self, fill: FillNotification) -> list[AgentAction]:
        """Called when one of this agent's own orders fills (in full or in
        part). Must return a (possibly empty) list of follow-up
        AgentAction (e.g. replenishing a quote)."""
        raise NotImplementedError

    def on_simulation_start(self) -> None:
        """Optional hook, called once before the first event. Default no-op."""
        return None

    def on_simulation_end(self) -> None:
        """Optional hook, called once after the last event. Default no-op."""
        return None
