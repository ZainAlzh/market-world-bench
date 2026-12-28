"""Forecast files and the append-only ledger that proves when each one was posted."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np


TAIL = 1 << 16  # bytes read back when appending to the ledger; a line is well under 2 KB


def write_forecast(path: Path, *, lane: str, cutoff: int, markets, horizons, levels, quantiles, draws=None, notes=None) -> None:
    draws = np.empty((0, len(markets), len(horizons)), np.float32) if draws is None else draws
    head = {"lane": lane, "cutoff": int(cutoff), "markets": list(markets), "horizons": list(horizons), "notes": notes or {}}
    tmp = path.with_suffix(".part")
    with open(tmp, "wb") as f:
        np.savez_compressed(
            f, head=np.array(json.dumps(head)), levels=np.asarray(levels, np.float64),
            quantiles=np.asarray(quantiles, np.float32), draws=np.asarray(draws, np.float32),
        )
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_forecast(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {**json.loads(str(z["head"])), "levels": z["levels"], "quantiles": z["quantiles"], "draws": z["draws"]}


def check_forecast(fc: dict, *, lane: dict, cutoff: int, markets, horizons, needed: np.ndarray) -> None:
    """Raise unless the file answers this round for every market that has traded recently."""
    if fc["lane"] != lane["id"] or fc["cutoff"] != cutoff:
        raise ValueError("forecast is for another lane or round")
    if tuple(fc["markets"]) != tuple(markets) or tuple(fc["horizons"]) != tuple(horizons):
        raise ValueError("forecast covers other markets or horizons")
    levels, q, d = fc["levels"], fc["quantiles"], fc["draws"]
    if q.shape != (len(markets), len(horizons), len(levels)) or d.shape[1:] != (len(markets), len(horizons)):
        raise ValueError("forecast has the wrong shape")
    if not (len(levels) >= 5 and levels[0] > 0 and levels[-1] < 1 and (np.diff(levels) > 0).all()):
        raise ValueError("quantile levels must rise strictly between 0 and 1")
    if not np.isfinite(q[needed]).all() or (np.diff(q[needed], axis=-1) < 0).any():
        raise ValueError("quantiles are missing or out of order")
    if np.mean(q[needed][:, :, -1] <= q[needed][:, :, 0]) > 0.5:  # one flat forecast is a bad forecast; most is a fault
        raise ValueError("most forecasts have no width")
    if lane["kind"] == "regression" and (len(d) == 0 or not np.isfinite(d[:, needed]).all()):
        raise ValueError("joint draws are missing")


def file_sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _digest(entry: dict) -> str:
    return hashlib.sha256(json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class Ledger:
    """One JSON line per event. Each line carries the hash of the line before it, so an edited or removed line shows.
    Lines cut from the very end do not; only a copy kept elsewhere can reveal that."""

    def __init__(self, path: str | Path, clock=time.time):
        self.path, self.clock = Path(path), clock

    def append(self, **fields) -> dict:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a+b") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            size = f.seek(0, os.SEEK_END)
            whole, torn = b"", b""
            if size > 0:
                window = TAIL
                while True:
                    pos = max(0, size - window)
                    f.seek(pos)
                    chunk = f.read()
                    whole, sep, torn = chunk.rpartition(b"\n")
                    if pos == 0 or (sep == b"\n" and b"\n" in whole):
                        break
                    window *= 2
            if torn:
                self.path.with_name(f"{self.path.name}.torn-{time.time_ns()}").write_bytes(torn)
                f.truncate(size - len(torn))
                f.seek(0, os.SEEK_END)
            lines = whole.splitlines()
            last = json.loads(lines[-1]) if lines else {"seq": -1, "hash": "0" * 64}
            if torn:
                last = self._write(f, last, event="repaired", dropped=hashlib.sha256(torn).hexdigest())
            return self._write(f, last, **fields)

    def _write(self, f, last: dict, **fields) -> dict:
        entry = {"seq": last["seq"] + 1, "prev": last["hash"], "at": self.clock(), **fields}
        entry["hash"] = _digest(entry)
        f.write(json.dumps(entry, sort_keys=True).encode() + b"\n")
        f.flush()
        os.fsync(f.fileno())
        return entry

    def entries(self) -> list[dict]:
        return [json.loads(x) for x in self.path.read_text().splitlines()] if self.path.exists() else []

    def verify(self) -> list[dict]:
        prev, out = "0" * 64, self.entries()
        for i, e in enumerate(out):
            body = {k: v for k, v in e.items() if k != "hash"}
            if e["seq"] != i or e["prev"] != prev or _digest(body) != e["hash"]:
                raise ValueError(f"ledger line {i} does not follow from the one before it")
            prev = e["hash"]
        return out
