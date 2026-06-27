"""
tests/test_sync.py
STATUS: COMPLETE. Run with: python -m pytest tests/test_sync.py -v
These tests exist because exchange_twin/ingestion/sync.py is safety-critical;
"looks right" is not good enough for this file, it has to be verified.
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from exchange_twin.ingestion.sync import SymbolSyncManager, DiffEvent, SyncState


def ev(U, u, pu=None):
    return DiffEvent(first_update_id=U, final_update_id=u, prev_final_update_id=pu)


def test_buffers_before_snapshot():
    mgr = SymbolSyncManager(symbol="BTCUSDT")
    d = mgr.evaluate(ev(100, 105))
    assert d.kind.value == "buffer"
    assert mgr.state == SyncState.BUFFERING
    assert len(mgr.buffered_events) == 1


def test_discards_stale_events_on_snapshot():
    mgr = SymbolSyncManager(symbol="BTCUSDT")
    mgr.evaluate(ev(90, 95))    # stale, u=95 <= snapshot 100
    mgr.evaluate(ev(96, 102))   # straddles snapshot, should survive
    mgr.on_snapshot_fetched(last_update_id=100)
    assert len(mgr.buffered_events) == 1
    assert mgr.buffered_events[0].final_update_id == 102
    assert mgr.state == SyncState.AWAITING_FIRST


def test_finds_correct_first_event_spot():
    mgr = SymbolSyncManager(symbol="BTCUSDT")
    mgr.on_snapshot_fetched(last_update_id=100)
    # U=96,u=102 straddles 101 (100+1) -> should apply
    d = mgr.evaluate(ev(96, 102))
    assert d.should_apply
    assert mgr.state == SyncState.SYNCED
    assert mgr.last_applied_final_update_id == 102


def test_rejects_first_event_that_does_not_straddle():
    mgr = SymbolSyncManager(symbol="BTCUSDT")
    mgr.on_snapshot_fetched(last_update_id=100)
    # u=100 <= snapshot -> drop, not a valid first event
    d = mgr.evaluate(ev(95, 100))
    assert d.kind.value == "drop"
    assert mgr.state == SyncState.AWAITING_FIRST


def test_normal_continuity_spot():
    mgr = SymbolSyncManager(symbol="BTCUSDT")
    mgr.on_snapshot_fetched(last_update_id=100)
    mgr.evaluate(ev(96, 102))  # first applied, u=102
    d2 = mgr.evaluate(ev(103, 110))  # U == prev_u + 1 -> good
    assert d2.should_apply
    assert mgr.last_applied_final_update_id == 110


def test_gap_detected_spot():
    mgr = SymbolSyncManager(symbol="BTCUSDT")
    mgr.on_snapshot_fetched(last_update_id=100)
    mgr.evaluate(ev(96, 102))
    d2 = mgr.evaluate(ev(110, 115))  # expected U=103, got 110 -> GAP
    assert d2.is_gap
    assert mgr.state == SyncState.GAP_DETECTED
    assert mgr.gap_count == 1


def test_duplicate_retransmit_dropped_not_gap():
    mgr = SymbolSyncManager(symbol="BTCUSDT")
    mgr.on_snapshot_fetched(last_update_id=100)
    mgr.evaluate(ev(96, 102))
    d2 = mgr.evaluate(ev(96, 102))  # exact duplicate retransmit
    assert d2.kind.value == "drop"
    assert mgr.state == SyncState.SYNCED  # should NOT be treated as a gap


def test_futures_pu_continuity_good():
    mgr = SymbolSyncManager(symbol="BTCUSDT")
    mgr.on_snapshot_fetched(last_update_id=100)
    mgr.evaluate(ev(96, 102, pu=None))  # first event still uses spot-style join
    d2 = mgr.evaluate(ev(103, 110, pu=102))  # pu matches last applied u=102
    assert d2.should_apply


def test_futures_pu_continuity_gap():
    mgr = SymbolSyncManager(symbol="BTCUSDT")
    mgr.on_snapshot_fetched(last_update_id=100)
    mgr.evaluate(ev(96, 102, pu=None))
    d2 = mgr.evaluate(ev(120, 130, pu=119))  # pu=119 != last applied u=102 -> gap
    assert d2.is_gap


def test_resync_cycle_drops_then_buffers_then_resyncs():
    mgr = SymbolSyncManager(symbol="BTCUSDT")
    mgr.on_snapshot_fetched(last_update_id=100)
    mgr.evaluate(ev(96, 102))
    gap_decision = mgr.evaluate(ev(110, 115))
    assert gap_decision.is_gap

    # While gap is detected and before resync REST call returns, further
    # events must be dropped, not buffered (book is known-bad; buffering
    # stale-relative-to-nothing events would just grow memory pointlessly).
    d_during_gap = mgr.evaluate(ev(116, 120))
    assert d_during_gap.kind.value == "drop"

    # Caller kicks off REST resync.
    mgr.begin_resync()
    assert mgr.state == SyncState.RESYNCING
    d_during_resync = mgr.evaluate(ev(121, 125))
    assert d_during_resync.kind.value == "buffer"

    # New snapshot arrives.
    mgr.on_snapshot_fetched(last_update_id=123)
    assert mgr.state == SyncState.AWAITING_FIRST
    # event (121,125) should have survived discard since u=125 > 123
    assert any(e.final_update_id == 125 for e in mgr.buffered_events)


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
    print(f"\n{len(test_fns) - failures}/{len(test_fns)} passed")
    sys.exit(1 if failures else 0)
