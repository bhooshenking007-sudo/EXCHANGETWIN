#!/usr/bin/env python3
"""
scripts/smoke_test_ingestion.py
==================================
Run this on a machine with normal internet access (NOT inside the sandbox
this project was built in -- that sandbox blocks api.binance.com /
stream.binance.com at the network layer, confirmed via curl during
development).

What this does: connects to live Binance Spot for one symbol (default
BTCUSDT), runs the full ingestion pipeline (REST snapshot + WebSocket diff
stream + sync state machine + order book + Parquet storage) for a fixed
duration, then prints a summary so you can verify:
  - the WebSocket connection actually establishes
  - the REST snapshot fetch succeeds
  - sequence sync reaches SYNCED state
  - the book stays consistent (no BookCorruptedError) for the run duration
  - events are actually written to data_store/

Usage:
    python scripts/smoke_test_ingestion.py [SYMBOL] [DURATION_SECONDS]

Example:
    python scripts/smoke_test_ingestion.py BTCUSDT 30
"""
import asyncio
import logging
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from exchange_twin.common.schema import Market
from exchange_twin.ingestion.pipeline import SymbolIngestionPipeline
from exchange_twin.ingestion.storage import ParquetEventWriter
from exchange_twin.ingestion.sync import SyncState

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


async def main(symbol: str, duration_seconds: float) -> None:
    data_dir = os.path.join(os.path.dirname(__file__), "..", "data_store")
    writer = ParquetEventWriter(data_dir, flush_threshold=5_000)
    pipeline = SymbolIngestionPipeline(symbol=symbol, market=Market.SPOT, writer=writer)

    run_task = asyncio.create_task(pipeline.run())

    print(f"Running ingestion for {symbol} for {duration_seconds:.0f}s ...")
    await asyncio.sleep(duration_seconds)

    pipeline.stop()
    writer.flush_fragments()
    try:
        await asyncio.wait_for(run_task, timeout=5.0)
    except asyncio.TimeoutError:
        run_task.cancel()

    print("\n--- SMOKE TEST SUMMARY ---")
    print(f"symbol:              {symbol}")
    print(f"sync state:          {pipeline.sync_mgr.state}")
    print(f"gap count:           {pipeline.sync_mgr.gap_count}")
    print(f"last_update_id:      {pipeline.book.last_update_id}")
    bb, ba = pipeline.book.top_of_book()
    print(f"best bid / ask:      {bb} / {ba}")
    bci = pipeline.book.last_bci
    print(f"book consistent:     {bci.is_consistent if bci else 'never validated'}")

    if pipeline.sync_mgr.state == SyncState.SYNCED:
        print("\nRESULT: PASS -- pipeline reached SYNCED state and ran without a fatal error.")
    else:
        print(f"\nRESULT: CHECK -- pipeline ended in state {pipeline.sync_mgr.state}, "
              f"investigate logs above before trusting this for live use.")


if __name__ == "__main__":
    symbol = sys.argv[1] if len(sys.argv) > 1 else "BTCUSDT"
    duration = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
    asyncio.run(main(symbol, duration))
