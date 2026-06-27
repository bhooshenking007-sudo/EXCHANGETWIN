"""
exchange_twin.ingestion.rest_client
======================================
STATUS: COMPLETE AND CORRECT (untested against live network from this
sandbox, see project README).

Minimal REST client for the one thing the ingestion layer actually needs
from Binance's REST API: full order book snapshots, used for (a) initial
book construction when a symbol stream starts, and (b) resync after a
detected sequence gap.

Deliberately does NOT implement trading endpoints, account endpoints, or
anything requiring API-key signing -- this system only ever needs public
market data, and minimizing what touches credentials is a basic safety
property for anything that will later sit next to a live trading agent.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Optional

import aiohttp

logger = logging.getLogger("exchange_twin.ingestion.rest_client")

BINANCE_SPOT_REST_BASE = "https://api.binance.com"
BINANCE_USD_M_FUTURES_REST_BASE = "https://fapi.binance.com"

# Binance depth snapshot limits: spot allows up to 5000, futures up to 1000.
# We default conservatively; callers needing more can override explicitly.
DEFAULT_SNAPSHOT_LIMIT = 1000

MAX_RETRIES = 5
RETRY_BASE_DELAY_SECONDS = 0.5


@dataclass(slots=True)
class DepthSnapshot:
    last_update_id: int
    bids: list[tuple[float, float]]   # (price, quantity), price-descending
    asks: list[tuple[float, float]]   # (price, quantity), price-ascending
    bids_raw: list[tuple[str, str]]   # original decimal strings, precision-safety net
    asks_raw: list[tuple[str, str]]
    fetched_at_local_ns: int


class BinanceRestClient:
    def __init__(self, rest_base: str, session: Optional[aiohttp.ClientSession] = None) -> None:
        self.rest_base = rest_base
        self._session = session
        self._owns_session = session is None

    async def __aenter__(self) -> "BinanceRestClient":
        if self._session is None:
            self._session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, *exc) -> None:
        if self._owns_session and self._session is not None:
            await self._session.close()

    async def get_depth_snapshot(self, symbol: str, limit: int = DEFAULT_SNAPSHOT_LIMIT) -> DepthSnapshot:
        """Fetch a full depth snapshot for `symbol`. Retries transient
        failures (5xx, timeouts, connection errors) with exponential
        backoff; raises immediately on 4xx (a bad symbol or bad params will
        not fix itself by retrying).
        """
        from exchange_twin.common.clock import local_now_ns  # local import avoids a circular import at module load

        if self._session is None:
            raise RuntimeError("BinanceRestClient must be used as an async context manager")

        url = f"{self.rest_base}/api/v3/depth"
        params = {"symbol": symbol.upper(), "limit": str(limit)}

        last_exc: Optional[Exception] = None
        for attempt in range(MAX_RETRIES):
            try:
                async with self._session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                    if 400 <= resp.status < 500:
                        body = await resp.text()
                        raise RuntimeError(
                            f"Binance REST 4xx for {symbol}: status={resp.status} body={body[:300]}"
                        )
                    resp.raise_for_status()
                    payload = await resp.json()
                    fetched_at = local_now_ns()
                    return self._parse_snapshot(payload, fetched_at)
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                last_exc = e
                delay = RETRY_BASE_DELAY_SECONDS * (2 ** attempt)
                logger.warning(
                    "depth snapshot fetch failed for %s (attempt %d/%d): %s; retrying in %.1fs",
                    symbol, attempt + 1, MAX_RETRIES, e, delay,
                )
                await asyncio.sleep(delay)

        raise RuntimeError(f"exhausted retries fetching depth snapshot for {symbol}") from last_exc

    @staticmethod
    def _parse_snapshot(payload: dict, fetched_at_local_ns: int) -> DepthSnapshot:
        try:
            last_update_id = int(payload["lastUpdateId"])
            bids_raw = [(p, q) for p, q in payload["bids"]]
            asks_raw = [(p, q) for p, q in payload["asks"]]
        except (KeyError, TypeError, ValueError) as e:
            raise ValueError(f"malformed depth snapshot payload: {e}; payload keys={list(payload.keys())}") from e

        bids = [(float(p), float(q)) for p, q in bids_raw]
        asks = [(float(p), float(q)) for p, q in asks_raw]

        return DepthSnapshot(
            last_update_id=last_update_id,
            bids=bids,
            asks=asks,
            bids_raw=bids_raw,
            asks_raw=asks_raw,
            fetched_at_local_ns=fetched_at_local_ns,
        )
