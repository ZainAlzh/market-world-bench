"""Five-minute last-trade prices. The first value stored for a bar is final; later differences are only logged."""
from __future__ import annotations

import hashlib
import sqlite3
import time
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS bars(market TEXT, t INTEGER, close REAL NOT NULL, trades INTEGER NOT NULL,
  source TEXT NOT NULL, PRIMARY KEY(market, t)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS revisions(seen_at REAL, market TEXT, t INTEGER, kept REAL, later REAL, source TEXT);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class BarStore:
    def __init__(self, path: str | Path, bar: int = 300):
        self.bar = bar
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), timeout=60, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)

    def add(self, rows: list[tuple[str, int, float, int]], source: str) -> int:
        """Store (market, bar open, last price, trades) rows. Returns how many bars were new."""
        bad = [r for r in rows if r[1] % self.bar or not (r[2] > 0.0 and np.isfinite(r[2])) or r[3] < 1]
        if bad:
            raise ValueError(f"invalid bar {bad[0]}")
        self.db.execute("BEGIN IMMEDIATE")
        try:
            self.db.execute("CREATE TEMP TABLE incoming(market TEXT, t INTEGER, close REAL, trades INTEGER)")
            self.db.executemany("INSERT INTO incoming VALUES (?,?,?,?)", rows)
            self.db.execute(
                "INSERT INTO revisions SELECT ?, i.market, i.t, b.close, i.close, ? FROM incoming i "
                "JOIN bars b ON b.market = i.market AND b.t = i.t WHERE abs(b.close / i.close - 1) > 1e-9",
                (time.time(), source),
            )
            before = self.db.total_changes
            self.db.execute(
                "INSERT OR IGNORE INTO bars SELECT market, t, close, trades, ? FROM incoming", (source,)
            )
            new = self.db.total_changes - before
            self.db.execute("DROP TABLE incoming")
            self.db.execute("COMMIT")
            return new
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def close(self) -> None:
        """Folds the write-ahead log into the main file, so a plain copy of it is complete."""
        self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self.db.close()

    def through(self) -> int:
        """Every market is complete up to this time."""
        row = self.db.execute("SELECT value FROM meta WHERE key='through'").fetchone()
        return int(row[0]) if row else 0

    def set_through(self, t: int) -> None:
        if t < self.through():
            raise ValueError("cannot move the store's end time backwards")
        self.db.execute("INSERT OR REPLACE INTO meta VALUES ('through', ?)", (str(int(t)),))

    def closes(self, markets: tuple[str, ...], end: int, bars: int) -> tuple[np.ndarray, np.ndarray]:
        """Bar open times [T] and last prices [T, markets] for bars that closed by `end`; NaN = no trade."""
        if end % self.bar:
            raise ValueError("end must fall on a bar boundary")
        start = end - bars * self.bar
        times = np.arange(start, end, self.bar, dtype=np.int64)
        out = np.full((bars, len(markets)), np.nan)
        for j, market in enumerate(markets):
            got = self.db.execute(
                "SELECT t, close FROM bars WHERE market=? AND t>=? AND t<?", (market, start, end)
            ).fetchall()
            if got:
                t, c = np.array(got, dtype=np.float64).T
                out[((t - start) // self.bar).astype(np.int64), j] = c
        return times, out


def panel_sha256(times: np.ndarray, closes: np.ndarray) -> str:
    """Fingerprint of exactly what a lane was allowed to see."""
    h = hashlib.sha256()
    h.update(np.asarray(times, dtype="<i8").tobytes())
    h.update(np.where(np.isnan(closes), -1.0, closes).astype("<f8").tobytes())
    return h.hexdigest()


def last_price_bars(time_ms: np.ndarray, price: np.ndarray, bar: int) -> list[tuple[int, float, int]]:
    """Collapse trades to (bar open, last price, trade count). A trade exactly on a boundary opens the next bar."""
    if len(time_ms) == 0:
        return []
    order = np.argsort(time_ms, kind="stable")
    slot, price = (np.asarray(time_ms)[order] // (bar * 1000)), np.asarray(price)[order]
    ends = np.flatnonzero(np.r_[slot[1:] != slot[:-1], True])
    counts = np.diff(np.r_[-1, ends])
    return [(int(slot[e]) * bar, float(price[e]), int(n)) for e, n in zip(ends, counts)]


def carry(closes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Last known price and its age in bars at each bar close. Before the first trade: NaN and a huge age."""
    seen = np.where(np.isnan(closes), -1, np.arange(len(closes))[:, None])
    last = np.maximum.accumulate(seen, axis=0)
    filled = np.where(last >= 0, np.take_along_axis(closes, np.maximum(last, 0), axis=0), np.nan)
    age = np.where(last >= 0, np.arange(len(closes))[:, None] - last, 10**9)
    return filled, age
