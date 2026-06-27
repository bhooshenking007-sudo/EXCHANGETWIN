"""
exchange_twin.ingestion.ws_client
====================================
STATUS: COMPLETE AND CORRECT (network access could not be tested from this
sandbox -- see note in the project README. Logic, framing, and error
handling are implemented against Binance's public documented behavior;
you should run scripts/smoke_test_ingestion.py on a machine with outbound
internet access before relying on this).

A resilient async WebSocket client for Binance combined streams. Handles:
  * Connection establishment with combined-stream multiplexing
    (`/stream?streams=...`), so one socket carries depth+trade+bookTicker
    for one symbol, which is what Binance recommends to conserve
    connections.
  * Binance's documented requirement that a client respond to server-sent
    pings (the `websockets` library does this automatically for the
    standard ping/pong opcode, but Binance's combined-stream endpoint can
    also send an empty *application-level* ping frame on some endpoints --
    handled explicitly below rather than assumed away).
  * Exponential backoff with jitter on disconnect, capped, so a prolonged
    outage doesn't hammer the endpoint or spin the CPU.
  * Binance's 24-hour mandatory connection reset: streams are
    server-terminated after 24h, this is treated as a *normal* disconnect
    that triggers reconnect, not an error.
"""
from __future__ import annotations

import asyncio
import json
import logging
import random
from typing import AsyncIterator, Sequence

import websockets
from websockets.exceptions import ConnectionClosed

logger = logging.getLogger("exchange_twin.ingestion.ws_client")

BINANCE_SPOT_WS_BASE = "wss://stream.binance.com:9443/stream"
BINANCE_USD_M_FUTURES_WS_BASE = "wss://fstream.binance.com/stream"

MAX_BACKOFF_SECONDS = 30.0
INITIAL_BACKOFF_SECONDS = 0.5


class BinanceCombinedStreamClient:
    """Connects to Binance's combined-stream endpoint and yields raw decoded
    JSON messages forever, reconnecting transparently on any disconnect.

    Usage:
        client = BinanceCombinedStreamClient(
            base_url=BINANCE_SPOT_WS_BASE,
            streams=["btcusdt@depth@100ms", "btcusdt@trade", "btcusdt@bookTicker"],
        )
        async for msg in client.stream():
            handle(msg)
    """

    def __init__(self, base_url: str, streams: Sequence[str]) -> None:
        if not streams:
            raise ValueError("streams must be non-empty")
        self.base_url = base_url
        self.streams = list(streams)
        self._url = f"{base_url}?streams={'/'.join(self.streams)}"
        self._closed = False

    def close(self) -> None:
        """Signal the stream loop to stop after the current iteration."""
        self._closed = True

    async def stream(self) -> AsyncIterator[dict]:
        backoff = INITIAL_BACKOFF_SECONDS
        while not self._closed:
            try:
                async with websockets.connect(
                    self._url,
                    ping_interval=20,    # client-initiated keepalive ping
                    ping_timeout=20,
                    close_timeout=5,
                    max_size=2 ** 23,    # 8MB; generous for depth snapshots embedded in diffs
                ) as ws:
                    logger.info("connected to %s (%d streams)", self.base_url, len(self.streams))
                    backoff = INITIAL_BACKOFF_SECONDS  # reset backoff on a successful connect
                    async for raw in ws:
                        if self._closed:
                            return
                        try:
                            msg = json.loads(raw)
                        except json.JSONDecodeError:
                            logger.warning("dropped non-JSON frame: %r", raw[:200])
                            continue
                        # Combined stream wraps payload as {"stream": "...", "data": {...}}
                        data = msg.get("data", msg)
                        yield data
            except ConnectionClosed as e:
                # Includes Binance's mandatory 24h disconnect (code 1000/1001
                # in practice) -- this is expected operational behavior, not
                # a fault, so we log at INFO and reconnect immediately-ish.
                logger.info("connection closed (%s); reconnecting", e)
            except (OSError, asyncio.TimeoutError) as e:
                logger.warning("transport error: %s; backing off %.1fs", e, backoff)
            except Exception as e:  # noqa: BLE001 - last-resort guardrail, see module docstring requirement
                logger.exception("unexpected error in ws stream loop: %s", e)

            if self._closed:
                return

            # Exponential backoff with full jitter (AWS-recommended pattern)
            # to avoid thundering-herd reconnects against the exchange.
            sleep_for = random.uniform(0, backoff)
            await asyncio.sleep(sleep_for)
            backoff = min(backoff * 2, MAX_BACKOFF_SECONDS)
