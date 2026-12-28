"""Command line: round, status, verify."""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

from . import config, files, rounds
from .store import BarStore


def build(spec: dict):
    """An object described in the site file as {"class": "module:Name", "args": {...}}."""
    module, name = spec["class"].split(":")
    return getattr(importlib.import_module(module), name)(**spec.get("args", {}))


def _resolve_path(base: Path, raw: str) -> str:
    p = Path(raw).expanduser()
    return str((p if p.is_absolute() else base / p).resolve())


def open_site(path: str) -> tuple[config.Config, dict, object]:
    site_path = Path(path).resolve()
    base = site_path.parent
    site = json.loads(site_path.read_text())
    site["rules"] = _resolve_path(base, site["rules"])  # a new release must not change the rules mid-round
    site["state"] = _resolve_path(base, site["state"])
    if site.get("models"):
        site["models"] = _resolve_path(base, site["models"])
    if site.get("copy"):
        site["copy"] = _resolve_path(base, site["copy"])
    cfg = config.load(site["rules"])
    feed_path = site["feed"].get("path")
    if feed_path:
        resolved_feed_path = _resolve_path(base, feed_path)
        if resolved_feed_path not in sys.path:
            sys.path.insert(0, resolved_feed_path)
    return cfg, site, build(site["feed"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mwbench")
    ap.add_argument("--site", required=True, help="this machine's paths and thread counts")
    ap.add_argument("command", choices=("round", "status", "verify"))
    a = ap.parse_args(argv)
    cfg, site, feed = open_site(a.site)
    state = Path(site["state"])

    if a.command == "round":
        cutoff = rounds.latest_cutoff(cfg, time.time())
        try:
            result = rounds.run(cfg, site, feed, cutoff, guests=[build(g) for g in site.get("guests", [])])
        except rounds.RoundRefused as e:
            print(f"round refused: {e}", file=sys.stderr)
            return 1
        except Exception as e:
            files.Ledger(state / "ledger.jsonl").append(event="failed", round=config.stamp(cutoff), why=f"{type(e).__name__}: {e}")
            write_status(cfg, state)
            print(f"round failed: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
        write_status(cfg, state)
        print(json.dumps(result))
        return 0 if not result["failed"] else 1
    if a.command == "status":
        print(json.dumps(write_status(cfg, state), indent=1))
        return 0
    entries = files.Ledger(state / "ledger.jsonl").verify()
    checked = 0
    for e in entries:
        path = state / "rounds" / e.get("round", "") / f"{e.get('lane')}.npz"
        if e["event"] == "posted":
            if not path.exists() or files.file_sha256(path) != e["forecast"]:
                raise SystemExit(f"{path} is missing or is not the file that was posted")
            checked += 1
    copy_dir = site.get("copy")
    if copy_dir:
        copy = Path(copy_dir) / "ledger.jsonl"
        if not copy.exists():
            raise SystemExit("there is no second copy, so lines cut from the end could not be noticed")
        if not (state / "ledger.jsonl").read_bytes().startswith(copy.read_bytes()):
            raise SystemExit("the ledger no longer contains everything in its second copy")
        print(f"ledger intact: {len(entries)} lines, {checked} forecast files match, second copy agrees")
    else:
        print(
            f"ledger intact: {len(entries)} lines, {checked} forecast files match "
            "(no second copy configured; trailing truncation cannot be detected)"
        )
    return 0


def write_status(cfg, state: Path) -> dict:
    state.mkdir(parents=True, exist_ok=True)
    s = rounds.coverage(cfg, state, time.time())
    store = BarStore(state / "bars.sqlite3", cfg.bar)
    try:
        s["changed_bars"] = store.db.execute("SELECT count(*) FROM revisions").fetchone()[0]
        through = store.through()
        s["prices_through"] = config.stamp(through) if through else None
    finally:
        store.close()
    s["season_start"] = cfg.raw["season_start"]
    s["written_at"] = round(time.time())
    tmp = state / "status.part"
    tmp.write_text(json.dumps(s, indent=1))
    tmp.replace(state / "status.json")
    return s


if __name__ == "__main__":
    raise SystemExit(main())
