import io
import json
import urllib.error
from pathlib import Path

import numpy as np
import pytest

from mwbench import cli, config, feeds, files, rounds, score
from mwbench.store import BarStore

ROOT = Path(__file__).resolve().parents[1]
CFG = config.load()
CUT = 1798070400  # 2026-12-24 00:00 UTC


class _FakeResponse:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self) -> bytes:
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _baseline_rules(tmp_path: Path) -> Path:
    """Copy bench.json with only the two regression lanes so real worker subprocesses run without GPU weights."""
    raw = json.loads((ROOT / "bench.json").read_text())
    raw["lanes"] = [lane for lane in raw["lanes"] if lane["kind"] == "regression"]
    rules_path = tmp_path / "bench.baselines.json"
    rules_path.write_text(json.dumps(raw))
    (tmp_path / "regression.json").write_text((ROOT / "regression.json").read_text())
    return rules_path


def test_hyperliquid_feed_chunks_filters_and_retries(tmp_path):
    calls = []
    flaked = {"done": False}

    def opener(req, timeout=15.0):
        body = json.loads(req.data.decode())
        coin = body["req"]["coin"]
        start_ms = body["req"]["startTime"]
        end_ms = body["req"]["endTime"]
        calls.append((coin, start_ms, end_ms))
        if coin == "BTC" and not flaked["done"]:
            flaked["done"] = True
            raise urllib.error.HTTPError(req.full_url, 429, "rate limited", {}, io.BytesIO(b""))
        candles = [
            {"t": start_ms, "T": start_ms + 299_999, "s": coin, "i": "5m", "c": "101.5", "n": 12},
            {"t": start_ms + 300_000, "T": start_ms + 599_999, "s": coin, "i": "5m", "c": "102.0", "n": 0},  # zero trades ignored
            {"t": end_ms + 1, "T": end_ms + 300_000, "s": coin, "i": "5m", "c": "999.0", "n": 5},  # after cut-off ignored
        ]
        return _FakeResponse(json.dumps(candles).encode())

    store = BarStore(tmp_path / "bars.sqlite3", bar=300)
    try:
        feed = feeds.HyperliquidFeed(history_days=28, max_workers=2, retries=3, opener=opener)
        added = feed.update(store, ("BTC", "xyz:NVDA"), CUT)
        # 28 days = 8064 bars -> 3 chunks of <= 4000 bars per market (6 chunks total, 1 valid bar per chunk)
        assert added == 6
        assert store.through() == CUT
        assert len([c for c in calls if c[0] == "BTC"]) == 4  # 3 chunks + 1 retry on 429
        assert len([c for c in calls if c[0] == "xyz:NVDA"]) == 3
        # Zero-trade and post-cutoff candles must never be stored
        assert store.db.execute("SELECT count(*) FROM bars WHERE close = 102.0 OR close = 999.0").fetchone()[0] == 0
    finally:
        store.close()


def test_hyperliquid_feed_failure_does_not_advance_through(tmp_path):
    def broken_opener(req, timeout=15.0):
        raise urllib.error.HTTPError(req.full_url, 400, "bad request", {}, io.BytesIO(b""))

    store = BarStore(tmp_path / "bars.sqlite3", bar=300)
    try:
        feed = feeds.HyperliquidFeed(history_days=1, max_workers=1, retries=2, opener=broken_opener)
        with pytest.raises(RuntimeError, match="candleSnapshot failed"):
            feed.update(store, ("BTC",), CUT)
        assert store.through() == 0
    finally:
        store.close()


def test_synthetic_feed_and_real_worker_subprocess_end_to_end(tmp_path, monkeypatch, capsys):
    rules_path = _baseline_rules(tmp_path)
    cfg = config.load(rules_path)
    state_dir = tmp_path / "state"
    site = {
        "rules": str(rules_path),
        "state": str(state_dir),
        "models": str(tmp_path / "models"),
        "copy": None,
        "code": "test-sha",
        "feed": {"class": "mwbench.feeds:SyntheticFeed", "args": {"history_days": 28, "seed": 11}},
        "threads": {"regression": 1},
        "guests": [],
    }
    site_path = tmp_path / "site.json"
    site_path.write_text(json.dumps(site))

    feed = feeds.SyntheticFeed(history_days=28, seed=11)
    now = [float(CUT + 5)]

    def clock():
        now[0] += 0.05
        return now[0]

    result = rounds.run(cfg, site, feed, CUT, clock=clock)
    assert result["posted"] == 2
    assert result["failed"] == {}
    assert result["settled"] == 0

    # CLI status & verify without a second copy (pin wall clock to just after this round)
    monkeypatch.setattr(cli.time, "time", lambda: float(CUT + 60))
    assert cli.main(["--site", str(site_path), "status"]) == 0
    status_out = json.loads(capsys.readouterr().out)
    assert status_out["rounds"] == 1
    assert status_out["complete"] == 1

    assert cli.main(["--site", str(site_path), "verify"]) == 0
    verify_out = capsys.readouterr().out
    assert "2 forecast files match" in verify_out
    assert "no second copy configured" in verify_out

    # Enable a second copy and confirm truncation detection works
    copy_dir = tmp_path / "mirror"
    copy_dir.mkdir()
    (copy_dir / "ledger.jsonl").write_bytes((state_dir / "ledger.jsonl").read_bytes())
    site["copy"] = str(copy_dir)
    site_path.write_text(json.dumps(site))
    assert cli.main(["--site", str(site_path), "verify"]) == 0
    assert "second copy agrees" in capsys.readouterr().out

    # Truncate the primary ledger by one line; verify must fail against the mirror
    lines = (state_dir / "ledger.jsonl").read_text().splitlines()
    (state_dir / "ledger.jsonl").write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(SystemExit, match="second copy"):
        cli.main(["--site", str(site_path), "verify"])


def test_cli_round_refused_does_not_pollute_ledger(tmp_path, monkeypatch, capsys):
    rules_path = _baseline_rules(tmp_path)
    state_dir = tmp_path / "state"
    site = {
        "rules": str(rules_path),
        "state": str(state_dir),
        "models": str(tmp_path / "models"),
        "copy": None,
        "code": "test-sha",
        "feed": {"class": "mwbench.feeds:SyntheticFeed", "args": {"history_days": 28}},
        "threads": {"regression": 1},
    }
    site_path = tmp_path / "site.json"
    site_path.write_text(json.dumps(site))

    # Simulate running outside the 4-minute posting window
    monkeypatch.setattr(cli.time, "time", lambda: float(CUT + 600))
    rc = cli.main(["--site", str(site_path), "round"])
    assert rc == 1
    assert "round refused" in capsys.readouterr().err
    assert not (state_dir / "ledger.jsonl").exists()


def test_feed_hole_leaves_no_orphan_round_directory(tmp_path):
    class EmptyFeed:
        def update(self, store, markets, end, give_up_at=None):
            store.set_through(end)

    site = {"state": str(tmp_path), "code": "test", "threads": {}, "rules": "", "models": ""}
    with pytest.raises(rounds.RoundRefused, match="hole"):
        rounds.run(CFG, site, EmptyFeed(), CUT, clock=lambda: float(CUT + 10))
    assert not (tmp_path / "rounds" / config.stamp(CUT)).exists()


def test_ledger_handles_lines_and_torn_tails_larger_than_64kib(tmp_path):
    led = files.Ledger(tmp_path / "ledger.jsonl")
    big_note = "x" * 70_000
    led.append(event="opened", note=big_note)
    led.append(event="posted", lane="har-x")
    with open(led.path, "ab") as f:
        f.write(b'{"seq": 2, "broken": "' + (b"y" * 70_000))
    led.append(event="missed", lane="har-x-clock")
    entries = led.verify()
    assert [e["seq"] for e in entries] == [0, 1, 2, 3]
    assert [e["event"] for e in entries] == ["opened", "posted", "repaired", "missed"]


def test_store_close_checkpoints_wal_and_variogram_validates_inputs(tmp_path):
    db_path = tmp_path / "bars.sqlite3"
    store = BarStore(db_path)
    store.add([("BTC", 300, 100.0, 1)], "test")
    store.close()
    wal_path = tmp_path / "bars.sqlite3-wal"
    assert not wal_path.exists() or wal_path.stat().st_size == 0

    with pytest.raises(ValueError, match="at least two"):
        score.variogram(np.ones((4, 1)), np.ones(1), np.ones(1))
    with pytest.raises(ValueError, match="finite and positive"):
        score.variogram(np.ones((4, 2)), np.ones(2), np.array([1.0, 0.0]))

    # Stray files like macOS .DS_Store inside state/rounds must not crash settle() or outcomes_due()
    (tmp_path / "rounds").mkdir()
    (tmp_path / "rounds" / ".DS_Store").write_bytes(b"junk")
    store = BarStore(db_path)
    try:
        assert rounds.settle(CFG, tmp_path, store) == 0
        assert rounds.outcomes_due(CFG, tmp_path, CUT + 86400) == (0, 0, 0)
    finally:
        store.close()
