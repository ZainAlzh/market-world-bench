"""Public price feeds for market-world-bench.

HyperliquidFeed pulls closed 5-minute candles from Hyperliquid's public /info
endpoint using only the Python standard library. SyntheticFeed generates a
deterministic correlated Student-t panel offline for local testing and CI.
"""
from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from .store import BarStore

INTERVALS = {
    60: "1m",
    180: "3m",
    300: "5m",
    900: "15m",
    1800: "30m",
    3600: "1h",
}

DEFAULT_API_URL = "https://api.hyperliquid.xyz/info"
MAX_CANDLES_PER_CALL = 4000


class HyperliquidFeed:
    """Pulls closed bars for every configured market from Hyperliquid's public /info API."""

    def __init__(
        self,
        url: str = DEFAULT_API_URL,
        *,
        history_days: int = 28,
        overlap_bars: int = 2,
        max_workers: int = 4,
        timeout: float = 15.0,
        retries: int = 4,
        opener=None,
    ):
        self.url = url
        self.history_days = history_days
        self.overlap_bars = overlap_bars
        self.max_workers = max(1, int(max_workers))
        self.timeout = float(timeout)
        self.retries = max(1, int(retries))
        self._opener = opener or urllib.request.urlopen

    def update(self, store: BarStore, markets: tuple[str, ...], end: int, give_up_at: float | None = None) -> int:
        if end % store.bar:
            raise ValueError("end must fall on a bar boundary")
        interval = INTERVALS.get(store.bar)
        if interval is None:
            raise ValueError(f"unsupported bar interval for Hyperliquid candleSnapshot: {store.bar}s")
        horizon_start = end - self.history_days * 86400
        through = store.through()
        start = horizon_start if through == 0 else max(horizon_start, through - self.overlap_bars * store.bar)
        if start >= end:
            return 0

        rows: list[tuple[str, int, float, int]] = []
        with ThreadPoolExecutor(max_workers=min(self.max_workers, max(1, len(markets)))) as pool:
            futures = {
                pool.submit(self._fetch_market, market, interval, store.bar, start, end, give_up_at): market
                for market in markets
            }
            for fut in as_completed(futures):
                rows.extend(fut.result())

        added = store.add(rows, source="hyperliquid-info") if rows else 0
        if end > store.through():
            store.set_through(end)
        return added

    def _fetch_market(
        self,
        market: str,
        interval: str,
        bar: int,
        start: int,
        end: int,
        give_up_at: float | None,
    ) -> list[tuple[str, int, float, int]]:
        rows: list[tuple[str, int, float, int]] = []
        chunk = MAX_CANDLES_PER_CALL * bar
        cursor = start
        while cursor < end:
            chunk_end = min(end, cursor + chunk)
            payload = {
                "type": "candleSnapshot",
                "req": {
                    "coin": market,
                    "interval": interval,
                    "startTime": cursor * 1000,
                    "endTime": chunk_end * 1000 - 1,
                },
            }
            candles = self._post_json(payload, market, give_up_at)
            for item in candles:
                bar_open = int(item["t"]) // 1000
                if bar_open < cursor or bar_open + bar > chunk_end or bar_open % bar != 0:
                    continue
                trades = int(item.get("n", 0))
                close = float(item["c"])
                if trades < 1 or not (close > 0.0 and math.isfinite(close)):
                    continue
                rows.append((market, bar_open, close, trades))
            cursor = chunk_end
        return rows

    def _post_json(self, payload: dict, market: str, give_up_at: float | None) -> list[dict]:
        body = json.dumps(payload).encode()
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "market-world-bench/0.1",
        }
        last_err: Exception | None = None
        for attempt in range(self.retries):
            if give_up_at is not None and time.time() >= give_up_at:
                raise TimeoutError(f"Hyperliquid feed timed out before fetching {market}")
            req_timeout = self.timeout
            if give_up_at is not None:
                req_timeout = max(1.0, min(self.timeout, give_up_at - time.time()))
            req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
            try:
                with self._opener(req, timeout=req_timeout) as resp:
                    data = json.loads(resp.read())
                if not isinstance(data, list):
                    raise ValueError(f"unexpected response for {market}: {type(data).__name__}")
                return data
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError, ValueError) as e:
                last_err = e
                if isinstance(e, urllib.error.HTTPError) and e.code not in (408, 429, 500, 502, 503, 504):
                    break
                if attempt + 1 < self.retries:
                    delay = min(4.0, 0.5 * (2**attempt))
                    if give_up_at is not None:
                        remaining = give_up_at - time.time()
                        if remaining <= 0:
                            break
                        delay = min(delay, remaining)
                    time.sleep(delay)
        raise RuntimeError(f"Hyperliquid candleSnapshot failed for {market}: {last_err}") from last_err


class SyntheticFeed:
    """Deterministic correlated Student-t price feed for offline smoke runs and tests."""

    def __init__(self, *, history_days: int = 28, seed: int = 7, drop_rate: float = 0.01):
        self.history_days = history_days
        self.seed = int(seed)
        self.drop_rate = float(drop_rate)

    def update(self, store: BarStore, markets: tuple[str, ...], end: int, give_up_at: float | None = None) -> int:
        if end % store.bar:
            raise ValueError("end must fall on a bar boundary")
        through = store.through()
        start = end - self.history_days * 86400 if through == 0 else through
        if start >= end:
            return 0

        steps = (end - start) // store.bar
        n = len(markets)
        anchor = np.full(n, 100.0, dtype=np.float64)
        if through > 0:
            for j, market in enumerate(markets):
                row = store.db.execute(
                    "SELECT close FROM bars WHERE market=? AND t<? ORDER BY t DESC LIMIT 1",
                    (market, start),
                ).fetchone()
                if row is not None:
                    anchor[j] = float(row[0])

        rng = np.random.default_rng((self.seed, start // store.bar))
        common = rng.standard_t(5.0, size=(steps, 1))
        idio = rng.standard_t(5.0, size=(steps, n))
        returns = np.clip(0.0012 * (0.55 * common + 0.83 * idio), -0.08, 0.08)
        prices = anchor[None, :] * np.exp(np.cumsum(returns, axis=0))
        keep = rng.random((steps, n)) >= self.drop_rate
        keep[-1, :] = True  # always trade on the boundary bar so the feed never looks like a hole

        rows: list[tuple[str, int, float, int]] = []
        times = np.arange(start, end, store.bar, dtype=np.int64)
        for i, bar_open in enumerate(times):
            t = int(bar_open)
            for j, market in enumerate(markets):
                if keep[i, j]:
                    rows.append((market, t, float(prices[i, j]), 10))
        added = store.add(rows, source="synthetic")
        store.set_through(end)
        return added
