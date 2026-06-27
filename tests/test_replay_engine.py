"""
tests/test_replay_engine.py
Run with: python tests/test_replay_engine.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from exchange_twin.common.schema import EventType, Market, MarketEvent, Side
from exchange_twin.evaluation.agent_interface import AgentAction, FillNotification, MarketView, TradingAgent
from exchange_twin.replay.engine import ReplayEngine


def make_event(ts, event_type, side, price, qty, final_update_id=0):
    return MarketEvent(
        timestamp_exchange=ts, timestamp_local=ts, sequence=final_update_id,
        symbol="BTCUSDT", market=Market.SPOT, event_type=event_type, side=side,
        price=price, quantity=qty, price_str=str(price), quantity_str=str(qty),
        final_update_id=final_update_id,
    )


class SimplePassiveQuoter(TradingAgent):
    """Places a single resting bid the first time it sees a market event,
    never re-quotes. Deterministic, simple, good for testing engine
    mechanics rather than agent sophistication."""
    def __init__(self):
        self.placed = False
        self.fills_seen = []

    def on_market_event(self, view: MarketView):
        if not self.placed and view.best_bid is not None:
            self.placed = True
            return [AgentAction(action_type="insert", order_id="my_bid_1", side=Side.BID, price=view.best_bid, quantity=1.0)]
        return []

    def on_fill(self, fill: FillNotification):
        self.fills_seen.append(fill)
        return []


def build_scenario():
    events = [
        make_event(1000, EventType.DEPTH_UPDATE, Side.BID, 100.0, 5.0, final_update_id=1),
        make_event(1000, EventType.DEPTH_UPDATE, Side.ASK, 100.5, 5.0, final_update_id=2),
        make_event(2000, EventType.TRADE, Side.BID, 100.0, 3.0, final_update_id=3),  # may fill our resting bid, once latency elapses
        make_event(50_000_000, EventType.TRADE, Side.BID, 100.0, 10.0, final_update_id=4),  # well past any latency window
    ]
    return events


def test_engine_runs_and_places_order():
    events = build_scenario()
    agent = SimplePassiveQuoter()
    engine = ReplayEngine(events, agent, seed=42)
    result = engine.run()
    assert result.n_events_processed == 4
    assert result.n_actions_issued == 1


def test_fill_only_after_latency_elapses():
    # The trade at ts=2000 happens almost immediately after the order is
    # placed at ts=1000 -- given placeholder latency (median ~2ms = 2e6 ns),
    # a trade at ts=2000 (only 1000ns later) should almost certainly NOT
    # yet have the order live (order not yet "in the book" until
    # now+latency). The trade at ts=50_000_000 (50ms later) should
    # definitely be past the latency window and should fill.
    events = build_scenario()
    agent = SimplePassiveQuoter()
    engine = ReplayEngine(events, agent, seed=42)
    result = engine.run()
    # The order is placed in response to the FIRST event (ts=1000) and its
    # effect (actually resting in self._resting_orders) only takes effect
    # at 1000 + sampled_latency. The trade at ts=2000 is processed by
    # _apply_due_pending_actions(2000) BEFORE checking for fills at that
    # timestamp, so whether it fills depends on whether sampled_latency <= 1000ns.
    # With a placeholder median latency of ~2,000,000ns, that's essentially
    # never -- so we expect the early trade to NOT fill, and the late trade
    # (50ms later) to fill once the order has had time to actually rest.
    assert len(agent.fills_seen) <= 1
    if agent.fills_seen:
        assert agent.fills_seen[0].timestamp_ns == 50_000_000


def test_determinism_same_seed_same_result():
    events = build_scenario()
    agent1 = SimplePassiveQuoter()
    engine1 = ReplayEngine(events, agent1, seed=123)
    result1 = engine1.run()

    agent2 = SimplePassiveQuoter()
    engine2 = ReplayEngine(events, agent2, seed=123)
    result2 = engine2.run()

    assert result1.n_events_processed == result2.n_events_processed
    assert result1.n_actions_issued == result2.n_actions_issued
    assert len(result1.fills) == len(result2.fills)
    for f1, f2 in zip(result1.fills, result2.fills):
        assert f1.timestamp_ns == f2.timestamp_ns
        assert f1.price == f2.price
        assert f1.quantity == f2.quantity


def test_different_seed_can_differ():
    # Not a strict requirement that different seeds MUST differ in this
    # particular toy scenario (the latency draws might not change the
    # outcome at all given how widely separated the trade timestamps are),
    # but the seeded RNG streams themselves must differ -- verify that
    # directly via the latency model rather than asserting on engine output.
    events = build_scenario()
    agent1 = SimplePassiveQuoter()
    engine1 = ReplayEngine(events, agent1, seed=1)
    agent2 = SimplePassiveQuoter()
    engine2 = ReplayEngine(events, agent2, seed=2)
    s1 = engine1.latency_model.sample_one_ns()
    s2 = engine2.latency_model.sample_one_ns()
    assert s1 != s2


def test_rejects_unsorted_events():
    events = build_scenario()
    events_shuffled = [events[2], events[0], events[1], events[3]]
    agent = SimplePassiveQuoter()
    try:
        ReplayEngine(events_shuffled, agent, seed=1)
        assert False, "expected ValueError for unsorted events"
    except ValueError as e:
        assert "sorted" in str(e)


if __name__ == "__main__":
    import inspect
    test_fns = [obj for name, obj in list(globals().items()) if name.startswith("test_") and inspect.isfunction(obj)]
    failures = 0
    for fn in test_fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL  {fn.__name__}: {e}")
        except Exception as e:
            failures += 1
            print(f"ERROR {fn.__name__}: {e!r}")
    print(f"\n{len(test_fns) - failures}/{len(test_fns)} passed")
    sys.exit(1 if failures else 0)
