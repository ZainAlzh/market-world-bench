"""The benchmark's rules, read from bench.json. Nothing here depends on the machine it runs on."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "bench.json"


@dataclass(frozen=True)
class Config:
    raw: dict
    sha256: str
    markets: tuple[str, ...]
    classes: tuple[str, ...]  # class of each market, in market order
    lanes: tuple[dict, ...]
    models: dict
    bar: int  # seconds
    round_every: int  # seconds
    deadline: int  # seconds after the cut-off
    horizons: tuple[int, ...]  # seconds after the cut-off
    history: int  # bars given to every lane
    stale: int  # seconds a last trade may be old and still count
    draws: int
    levels: tuple[float, ...]
    season_start: int | None  # unix seconds; no round is scored before it

    @property
    def steps(self) -> tuple[int, ...]:
        return tuple(h // self.bar for h in self.horizons)

    @property
    def lane_ids(self) -> tuple[str, ...]:
        return tuple(lane["id"] for lane in self.lanes)


def load(path: str | Path = DEFAULT_PATH) -> Config:
    raw = json.loads(Path(path).read_text())
    canonical = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
    start = raw["season_start"]
    cfg = Config(
        raw=raw,
        sha256=hashlib.sha256(canonical).hexdigest(),
        markets=tuple(m["id"] for m in raw["markets"]),
        classes=tuple(m["class"] for m in raw["markets"]),
        lanes=tuple(raw["lanes"]),
        models=raw["models"],
        bar=raw["bar_seconds"],
        round_every=raw["round_seconds"],
        deadline=raw["deadline_seconds"],
        horizons=tuple(raw["horizons_seconds"]),
        history=raw["history_days"] * 86400 // raw["bar_seconds"],
        stale=raw["stale_seconds"],
        draws=raw["draws"],
        levels=tuple(raw["quantile_levels"]),
        season_start=None if start is None else parse_time(start),
    )
    if len(set(cfg.markets)) != len(cfg.markets) or len(set(cfg.lane_ids)) != len(cfg.lanes):
        raise ValueError("market and lane ids must be unique")
    if any(h % cfg.bar for h in cfg.horizons) or min(cfg.horizons) <= cfg.deadline:
        raise ValueError("horizons must be whole bars and end after the posting deadline")
    return cfg


def parse_time(text: str) -> int:
    t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError(f"time needs a zone: {text}")
    return int(t.timestamp())


def stamp(t: int | float) -> str:
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H%MZ")
