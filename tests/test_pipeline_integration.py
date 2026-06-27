"""
tests/test_pipeline_integration.py
====================================
This test does NOT touch the network. It exercises SymbolIngestionPipeline's
message-handling logic directly with hand-built payloads shaped exactly like
real Binance depthUpdate/trade/bookTicker messages, plus a monkeypatched
snapshot fetch. This validates the *logic* (sync integration, book updates,
storage) end-to-end; it does not and cannot validate the live WebSocket/REST
transport itself from this sandbox (egress to Binance is blocked here).

Run with: python tests/test_pipeline_integration.py
"""
import asyncio
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from exchange_twin.common.schema import Market
from exchange_twin.ingestion.pipeline import SymbolIngestionPipeline
from exchange_twin.ingestion.rest_client import DepthSnapshot
from exchange_twin.ingestion.storage import ParquetEventWriter

TEST_DATA_DIR = "/tmp/exchange_twin_test_data"


async def _build_pipeline() -> SymbolIngestionPipeline:
    if os.path.exists(TEST_DATA_DIR):
        shutil.rmtree(TEST_DATA_DIR)
    writer = ParquetEventWriter(TEST_DATA_DIR, flush_threshold=10_000)
    pipeline = SymbolIngestionPipeline(symbol="BTCUSDT", market=Market.SPOT, writer=writer)
    return pipeline


def _fake_snapshot(last_update_id=1000):
    return DepthSnapshot(
        last_update_id=last_update_id,
        bids=[(100.0, 5.0), (99.5, 3.0)],
        asks=[(100.5, 4.0), (101.0, 2.0)],
        bids_raw=[("100.0", "5.0"), ("99.5", "3.0")],
        asks_raw=[("100.5", "4.0"), ("101.0", "2.0")],
        fetched_at_local_ns=0,
    )


async def test_snapshot_applies_and_syncs():
    pipeline = await _build_pipeline()
    pipeline.book.load_snapshot(*( [(100.0, 5.0), (99.5, 3.0)], [(100.5, 4.0), (101.0, 2.0)] ), last_update_id=1000)
    pipeline.sync_mgr.on_snapshot_fetched(1000)
    assert pipeline.book.best_bid() == 100.0
    assert pipeline.book.best_ask() == 100.5


async def test_depth_update_applies_after_snapshot():
    pipeline = await _build_pipeline()
    pipeline.book.load_snapshot([(100.0, 5.0)], [(100.5, 4.0)], last_update_id=1000)
    pipeline.sync_mgr.on_snapshot_fetched(1000)

    msg = {
        "e": "depthUpdate",
        "E": 1719400000000,
        "U": 1001,
        "u": 1005,
        "b": [["100.0", "7.5"]],
        "a": [],
    }
    await pipeline._handle_depth_update(msg, local_ts=1719400000000 * 1_000_000)
    assert pipeline.book.size_at(__import__("exchange_twin.common.schema", fromlist=["Side"]).Side.BID, 100.0) == 7.5
    assert pipeline.sync_mgr.last_applied_final_update_id == 1005


async def test_gap_triggers_resync_path():
    pipeline = await _build_pipeline()
    pipeline.book.load_snapshot([(100.0, 5.0)], [(100.5, 4.0)], last_update_id=1000)
    pipeline.sync_mgr.on_snapshot_fetched(1000)

    msg1 = {"e": "depthUpdate", "E": 1, "U": 1001, "u": 1005, "b": [["100.0", "7.5"]], "a": []}
    await pipeline._handle_depth_update(msg1, local_ts=0)
    assert pipeline.sync_mgr.last_applied_final_update_id == 1005

    # Gapped message: expected next U=1006, sending U=2000 -> should trigger gap.
    # Monkeypatch the resync to avoid a real network call; verify it's invoked.
    resync_called = {"count": 0}

    async def fake_trigger_resync():
        resync_called["count"] += 1
        pipeline.sync_mgr.begin_resync()
        snap = _fake_snapshot(last_update_id=2500)
        pipeline.book.load_snapshot(snap.bids, snap.asks, snap.last_update_id)
        pipeline.sync_mgr.on_snapshot_fetched(snap.last_update_id)

    pipeline._trigger_resync = fake_trigger_resync

    msg2 = {"e": "depthUpdate", "E": 2, "U": 2000, "u": 2010, "b": [], "a": []}
    await pipeline._handle_depth_update(msg2, local_ts=0)
    assert resync_called["count"] == 1
    assert pipeline.book.last_update_id == 2500


async def test_trade_message_updates_queue_engine():
    pipeline = await _build_pipeline()
    pipeline.book.load_snapshot([(100.0, 5.0)], [(100.5, 4.0)], last_update_id=1000)
    pipeline.sync_mgr.on_snapshot_fetched(1000)

    from exchange_twin.common.schema import PassiveOrderRecord, Side
    rec = PassiveOrderRecord(
        price_level=100.0, entry_time_ns=0, entry_size=1.0, remaining_size=1.0,
        side=Side.BID, level_queue_ahead=3.0,
    )
    pipeline.queue_engine.register_order("our_order_1", rec, level_total_size_at_entry=5.0)

    trade_msg = {"e": "trade", "T": 123, "p": "100.0", "q": "2.0", "m": True, "t": 999}
    pipeline._handle_trade(trade_msg, local_ts=0)

    est = pipeline.queue_engine.estimate("our_order_1", avg_trade_size_at_level=1.0)
    # 2.0 traded, 3.0 was ahead -> 1.0 should remain ahead of us, our own size untouched
    assert abs(est.estimated_queue_ahead - 1.0) < 1e-9


async def test_book_ticker_does_not_mutate_depth_book():
    pipeline = await _build_pipeline()
    pipeline.book.load_snapshot([(100.0, 5.0)], [(100.5, 4.0)], last_update_id=1000)
    pipeline.sync_mgr.on_snapshot_fetched(1000)

    bt_msg = {"u": 5000, "b": "999.0", "B": "1.0", "a": "999.5", "A": "1.0"}
    pipeline._handle_book_ticker(bt_msg, local_ts=0)
    # depth book must be untouched by bookTicker
    assert pipeline.book.best_bid() == 100.0
    assert pipeline.book.best_ask() == 100.5


async def test_events_written_to_parquet():
    pipeline = await _build_pipeline()
    pipeline.book.load_snapshot([(100.0, 5.0)], [(100.5, 4.0)], last_update_id=1000)
    pipeline.sync_mgr.on_snapshot_fetched(1000)

    msg = {"e": "depthUpdate", "E": 1719400000000, "U": 1001, "u": 1005, "b": [["100.0", "7.5"]], "a": []}
    await pipeline._handle_depth_update(msg, local_ts=0)
    pipeline.writer.flush_fragments()

    partition_dir = os.path.join(TEST_DATA_DIR, "BTCUSDT")
    assert os.path.exists(partition_dir), f"expected partition dir at {partition_dir}"
    date_dirs = os.listdir(partition_dir)
    assert len(date_dirs) == 1
    fragment_files = os.listdir(os.path.join(partition_dir, date_dirs[0]))
    assert any(f.endswith(".parquet") for f in fragment_files)

    import pyarrow.parquet as pq
    table = pq.read_table(os.path.join(partition_dir, date_dirs[0], fragment_files[0]))
    assert table.num_rows == 1
    assert table.column("symbol")[0].as_py() == "BTCUSDT"
    assert table.column("price")[0].as_py() == 100.0


async def run_all():
    tests = [
        test_snapshot_applies_and_syncs,
        test_depth_update_applies_after_snapshot,
        test_gap_triggers_resync_path,
        test_trade_message_updates_queue_engine,
        test_book_ticker_does_not_mutate_depth_book,
        test_events_written_to_parquet,
    ]
    failures = 0
    for t in tests:
        try:
            await t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"FAIL  {t.__name__}: {e}")
        except Exception as e:
            failures += 1
            print(f"ERROR {t.__name__}: {e!r}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    if os.path.exists(TEST_DATA_DIR):
        shutil.rmtree(TEST_DATA_DIR)
    return failures


if __name__ == "__main__":
    failures = asyncio.run(run_all())
    sys.exit(1 if failures else 0)
