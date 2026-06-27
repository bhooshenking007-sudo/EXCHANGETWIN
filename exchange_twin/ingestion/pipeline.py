"""
exchange_twin.ingestion.pipeline
===================================
STATUS: COMPLETE AND CORRECT in its logic; the live network path is
UNTESTED FROM THIS SANDBOX (egress to api.binance.com / stream.binance.com
is blocked here -- confirmed via curl, see project README). Run
scripts/smoke_test_ingestion.py on a machine with normal internet access
before trusting this against the live exchange.

This module is the actual orchestrator: for one symbol, it
  1. Opens the diff-depth (+ trade, + bookTicker) WebSocket stream and
     starts buffering immediately (sync.SymbolSyncManager state BUFFERING).
  2. Concurrently fetches a REST snapshot.
  3. Feeds buffered + live events through SymbolSyncManager to decide
     buffer/apply/drop/gap for each.
  4. On APPLY, updates the OrderBook and writes a normalized MarketEvent
     to the ParquetEventWriter.
  5. On GAP, triggers a fresh REST snapshot fetch and feeds it back into
     the sync manager (begin_resync -> on_snapshot_fetched), exactly the
     state machine sync.py implements.
  6. Maintains the queue estimation engine via on_trade_at_level /
     on_level_size_observed in the correct order (trade-driven changes
     before the next observed level-size diff is processed against it).
"""
from __future__ import annotations

import asyncio
import logging
from typing import Optional

from exchange_twin.common.clock import local_now_ns
from exchange_twin.common.schema import EventType, Market, MarketEvent, Side
from exchange_twin.data.reconstruction.order_book import BookCorruptedError, OrderBook
from exchange_twin.data.reconstruction.queue_model import QueueEstimationEngine
from exchange_twin.ingestion.rest_client import (
    BINANCE_SPOT_REST_BASE,
    BINANCE_USD_M_FUTURES_REST_BASE,
    BinanceRestClient,
)
from exchange_twin.ingestion.storage import ParquetEventWriter
from exchange_twin.ingestion.sync import DiffEvent, SymbolSyncManager
from exchange_twin.ingestion.ws_client import (
    BINANCE_SPOT_WS_BASE,
    BINANCE_USD_M_FUTURES_WS_BASE,
    BinanceCombinedStreamClient,
)

logger = logging.getLogger("exchange_twin.ingestion.pipeline")


class SymbolIngestionPipeline:
    """Owns the full ingest -> sync -> book -> storage lifecycle for one
    symbol on one market. Construct one of these per symbol you want to
    track; run multiple concurrently with asyncio.gather for multi-symbol
    ingestion (each gets its own WebSocket connection, per Binance's
    combined-stream-per-connection model).
    """

    def __init__(
        self,
        symbol: str,
        market: Market,
        writer: ParquetEventWriter,
        depth_speed_ms: int = 100,
    ) -> None:
        self.symbol = symbol.upper()
        self.market = market
        self.writer = writer
        self.depth_speed_ms = depth_speed_ms

        if market == Market.SPOT:
            self.ws_base = BINANCE_SPOT_WS_BASE
            self.rest_base = BINANCE_SPOT_REST_BASE
        elif market == Market.USD_M_FUTURES:
            self.ws_base = BINANCE_USD_M_FUTURES_WS_BASE
            self.rest_base = BINANCE_USD_M_FUTURES_REST_BASE
        else:
            raise NotImplementedError(
                f"market {market} not wired up in pipeline.py -- COIN_M_FUTURES REST/WS base "
                f"URLs differ from USD-M and are intentionally not implemented here; add "
                f"dapi.binance.com endpoints before using this for coin-margined contracts."
            )

        self.book = OrderBook(self.symbol)
        self.sync_mgr = SymbolSyncManager(symbol=self.symbol)
        self.queue_engine = QueueEstimationEngine()
        self._stopped = False

        streams = [
            f"{self.symbol.lower()}@depth@{self.depth_speed_ms}ms",
            f"{self.symbol.lower()}@trade",
            f"{self.symbol.lower()}@bookTicker",
        ]
        self.ws_client = BinanceCombinedStreamClient(base_url=self.ws_base, streams=streams)

        self._resync_in_progress = False

    def stop(self) -> None:
        self._stopped = True
        self.ws_client.close()

    async def run(self) -> None:
        """Main loop. Runs forever (until stop() is called or an
        unrecoverable error occurs). Kicks off the initial REST snapshot
        concurrently with starting to buffer WS events, per the documented
        sync algorithm (you must start buffering BEFORE or AT THE SAME TIME
        as fetching the snapshot, never after, or you risk a gap between
        snapshot time and "start of buffering" time that can never be
        closed)."""
        snapshot_task = asyncio.create_task(self._fetch_and_apply_snapshot())

        async for raw_msg in self.ws_client.stream():
            if self._stopped:
                break
            try:
                await self._handle_message(raw_msg)
            except BookCorruptedError as e:
                logger.error("%s: book corrupted, forcing resync: %s", self.symbol, e)
                await self._trigger_resync()
            except Exception:
                logger.exception("%s: unhandled error processing message; continuing", self.symbol)

        await snapshot_task

    async def _fetch_and_apply_snapshot(self) -> None:
        async with BinanceRestClient(self.rest_base) as rest:
            snapshot = await rest.get_depth_snapshot(self.symbol)
        self.book.load_snapshot(snapshot.bids, snapshot.asks, snapshot.last_update_id)
        self.sync_mgr.on_snapshot_fetched(snapshot.last_update_id)
        logger.info("%s: initial snapshot loaded, lastUpdateId=%d", self.symbol, snapshot.last_update_id)

    async def _trigger_resync(self) -> None:
        if self._resync_in_progress:
            return
        self._resync_in_progress = True
        self.sync_mgr.begin_resync()
        try:
            async with BinanceRestClient(self.rest_base) as rest:
                snapshot = await rest.get_depth_snapshot(self.symbol)
            self.book.load_snapshot(snapshot.bids, snapshot.asks, snapshot.last_update_id)
            self.sync_mgr.on_snapshot_fetched(snapshot.last_update_id)
            logger.info("%s: resync complete, new lastUpdateId=%d", self.symbol, snapshot.last_update_id)
        finally:
            self._resync_in_progress = False

    async def _handle_message(self, msg: dict) -> None:
        local_ts = local_now_ns()
        event_type_field = msg.get("e")  # Binance event-type discriminator: "depthUpdate", "trade", or absent for bookTicker

        if event_type_field == "depthUpdate":
            await self._handle_depth_update(msg, local_ts)
        elif event_type_field == "trade":
            self._handle_trade(msg, local_ts)
        elif "b" in msg and "a" in msg and "u" in msg and event_type_field is None:
            # bookTicker payload has no "e" field in Binance's schema, and is
            # distinguished structurally: top-of-book bid/ask + update id.
            self._handle_book_ticker(msg, local_ts)
        else:
            logger.debug("%s: unrecognized message shape, ignoring: keys=%s", self.symbol, list(msg.keys()))

    async def _handle_depth_update(self, msg: dict, local_ts: int) -> None:
        first_update_id = int(msg["U"])
        final_update_id = int(msg["u"])
        prev_final_update_id = int(msg["pu"]) if "pu" in msg else None

        decision = self.sync_mgr.evaluate(
            DiffEvent(
                first_update_id=first_update_id,
                final_update_id=final_update_id,
                prev_final_update_id=prev_final_update_id,
            )
        )

        if decision.is_gap:
            await self._trigger_resync()
            return
        if not decision.should_apply:
            return  # buffered or dropped; nothing to do yet

        bid_updates = [(float(p), float(q)) for p, q in msg.get("b", [])]
        ask_updates = [(float(p), float(q)) for p, q in msg.get("a", [])]

        # Update queue-tracking BEFORE applying the diff to the book, since
        # on_level_size_observed needs the previous total to compute the
        # cancellation-implied shrink ratio; trades are handled separately
        # via the @trade stream's on_trade_at_level call, which always
        # arrives as its own message and is applied as it's seen.
        for price, qty in bid_updates:
            self.queue_engine.on_level_size_observed(price, qty)
        for price, qty in ask_updates:
            self.queue_engine.on_level_size_observed(price, qty)

        self.book.apply_diff(bid_updates, ask_updates, final_update_id)
        # Periodic validation, not every single message -- see
        # OrderBook.validate_consistency docstring for the throughput
        # rationale. Here we validate every depth update since 100ms cadence
        # already throttles this to a sane rate; a raw-speed @depth@0ms feed
        # would want a sampled cadence instead.
        self.book.validate_consistency()

        event_time_ns = int(msg.get("E", msg.get("T", local_ts // 1_000_000))) * 1_000_000
        for price, qty in bid_updates + ask_updates:
            side = Side.BID if (price, qty) in bid_updates else Side.ASK
            event = MarketEvent(
                timestamp_exchange=event_time_ns,
                timestamp_local=local_ts,
                sequence=final_update_id,
                symbol=self.symbol,
                market=self.market,
                event_type=EventType.DEPTH_UPDATE,
                side=side,
                price=price,
                quantity=qty,
                price_str=repr(price),
                quantity_str=repr(qty),
                first_update_id=first_update_id,
                final_update_id=final_update_id,
            )
            self.writer.write_event_fragment(event)

    def _handle_trade(self, msg: dict, local_ts: int) -> None:
        price = float(msg["p"])
        qty = float(msg["q"])
        is_buyer_maker = bool(msg["m"])
        trade_id = int(msg["t"])
        event_time_ns = int(msg["T"]) * 1_000_000

        side = Side.from_is_buyer_maker(is_buyer_maker)
        # The resting side that absorbed this trade is `side`; that's the
        # price level whose queue we need to decrement.
        self.queue_engine.on_trade_at_level(price, qty)

        event = MarketEvent(
            timestamp_exchange=event_time_ns,
            timestamp_local=local_ts,
            sequence=trade_id,
            symbol=self.symbol,
            market=self.market,
            event_type=EventType.TRADE,
            side=side,
            price=price,
            quantity=qty,
            price_str=msg["p"],
            quantity_str=msg["q"],
            trade_id=trade_id,
            is_buyer_maker=is_buyer_maker,
        )
        self.writer.write_event_fragment(event)

    def _handle_book_ticker(self, msg: dict, local_ts: int) -> None:
        # bookTicker is a redundant, lower-latency confirmation channel for
        # top-of-book; we log it as its own event type for calibration
        # purposes (comparing book-ticker-implied spread vs our
        # depth-reconstructed spread is itself a useful consistency check,
        # wired up in calibration/ rather than here) but it does NOT
        # mutate the depth-derived OrderBook -- the depth stream remains
        # the single source of truth for book state.
        update_id = int(msg["u"])
        event_time_ns = local_ts  # bookTicker carries no exchange timestamp field
        for price_field, qty_field, side in (("b", "B", Side.BID), ("a", "A", Side.ASK)):
            event = MarketEvent(
                timestamp_exchange=event_time_ns,
                timestamp_local=local_ts,
                sequence=update_id,
                symbol=self.symbol,
                market=self.market,
                event_type=EventType.BOOK_TICKER,
                side=side,
                price=float(msg[price_field]),
                quantity=float(msg[qty_field]),
                price_str=msg[price_field],
                quantity_str=msg[qty_field],
            )
            self.writer.write_event_fragment(event)
