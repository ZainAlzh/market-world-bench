import json
import types

import numpy as np
import pytest

from mwbench import config, files, rounds
from mwbench.store import BarStore

CFG = config.load()
CUT = 1798070400  # 2026-12-24 00:00 UTC, on the two-hour schedule
LEVELS = np.array([0.1, 0.25, 0.5, 0.75, 0.9])


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        self.t += 0.01
        return self.t


class Feed:
    """Every market trades every bar at 100 until the cut-off and 110 after it."""

    def update(self, store, markets, end, give_up_at=None):
        start = max(store.through(), end - 9000 * 300)
        store.add([(m, t, 110.0 if t >= CUT else 100.0, 1) for m in markets for t in range(start, end, 300)], "test")
        store.set_through(end)


@pytest.fixture
def site(tmp_path):
    (tmp_path / "rounds").mkdir()
    return {"state": str(tmp_path), "code": "test", "threads": {}, "rules": "", "models": ""}


def workers(monkeypatch, clock, skip=(), late=(), bad=()):
    def start(cfg, site, folder):
        with np.load(folder / "inputs.npz") as z:
            assert int(z["times"][-1]) + 300 == int(z["cutoff"]) and np.nanmax(z["closes"]) == 100.0
        for lane in cfg.lanes:
            if lane["id"] in skip:
                continue
            q = np.sort(np.random.default_rng(0).standard_normal((58, len(CFG.horizons), 5)), axis=-1).astype(np.float32)
            if lane["id"] in bad:
                q[4, 1, 2] = np.nan
            files.write_forecast(folder / f"{lane['id']}.npz", lane=lane["id"], cutoff=int(z_cut(folder)), markets=cfg.markets, horizons=cfg.horizons,
                                 levels=LEVELS, quantiles=q, draws=np.zeros((4, 58, len(CFG.horizons))) if lane["kind"] == "regression" else None)
        if late:
            clock.t = CUT + CFG.deadline
        return {rounds.group_of(lane): types.SimpleNamespace(poll=lambda: 1, kill=lambda: None) for lane in cfg.lanes}

    monkeypatch.setattr(rounds, "start_workers", start)


def z_cut(folder):
    return config.parse_time(folder.name[:13] + ":" + folder.name[13:15] + "Z")


def test_a_full_round_is_posted_before_the_deadline_then_settled(site, monkeypatch, tmp_path):
    clock = Clock(CUT + 20)
    workers(monkeypatch, clock)
    r = rounds.run(CFG, site, Feed(), CUT, clock)
    assert r["posted"] == 10 and not r["failed"] and r["settled"] == 0
    assert not (tmp_path / "rounds" / "2026-12-24T0000Z" / "inputs.npz").exists()
    store = BarStore(tmp_path / "bars.sqlite3")
    Feed().update(store, CFG.markets, CUT + 7200)
    assert rounds.settle(CFG, tmp_path, store) == 5  # everything up to two hours, not four hours or the day ahead
    got = json.loads((tmp_path / "rounds" / "2026-12-24T0000Z" / "outcome.json").read_text())
    assert got["7200"]["counted"] == 58 and got["7200"]["move"][0] == pytest.approx(np.log(1.1)) and "86400" not in got
    assert rounds.settle(CFG, tmp_path, store) == 0  # an outcome is written once


@pytest.mark.parametrize("when", [CUT - 1, CUT + CFG.deadline - 1, CUT + 7200])
def test_a_round_outside_its_window_is_refused(site, when, tmp_path):
    with pytest.raises(rounds.RoundRefused):
        rounds.run(CFG, site, Feed(), CUT, Clock(when))
    assert not list((tmp_path / "rounds").iterdir()) and not (tmp_path / "ledger.jsonl").exists()


def test_a_round_cannot_be_run_twice(site, monkeypatch):
    clock = Clock(CUT + 20)
    workers(monkeypatch, clock)
    rounds.run(CFG, site, Feed(), CUT, clock)
    with pytest.raises(rounds.RoundRefused):
        rounds.run(CFG, site, Feed(), CUT, clock)


def test_one_broken_lane_does_not_stop_the_others(site, monkeypatch, tmp_path):
    clock = Clock(CUT + 20)
    workers(monkeypatch, clock, skip=("tirex-2-7d",), bad=("har-x",))
    r = rounds.run(CFG, site, Feed(), CUT, clock)
    assert r["posted"] == 8 and set(r["failed"]) == {"tirex-2-7d", "har-x"} and "exited" in r["failed"]["tirex-2-7d"]
    events = [e["event"] for e in files.Ledger(tmp_path / "ledger.jsonl").verify()]
    assert events.count("posted") == 8 and events.count("missed") == 2


def test_a_dormant_market_may_be_left_blank_but_a_live_one_may_not(site, monkeypatch, tmp_path):
    class Quiet(Feed):
        def update(self, store, markets, end, give_up_at=None):
            super().update(store, [m for m in markets if m != CFG.markets[4]], end)
            store.add([(CFG.markets[4], CUT - 7200, 100.0, 1)], "test")

    clock = Clock(CUT + 20)
    workers(monkeypatch, clock, bad=("har-x",))  # leaves market 4 blank
    assert rounds.run(CFG, site, Quiet(), CUT, clock)["posted"] == 10


def test_nothing_is_posted_after_the_deadline(site, monkeypatch, tmp_path):
    clock = Clock(CUT + 20)
    workers(monkeypatch, clock, late=True)
    r = rounds.run(CFG, site, Feed(), CUT, clock)
    assert r["posted"] == 0 and len(r["failed"]) == 10
    assert "posted" not in [e["event"] for e in files.Ledger(tmp_path / "ledger.jsonl").verify()]


def test_a_market_that_stopped_trading_is_left_out_of_the_outcome(tmp_path):
    store = BarStore(tmp_path / "bars.sqlite3")
    rows = [(m, t, 100.0, 1) for m in CFG.markets for t in range(CUT - 3600, CUT + 7200, 300) if not (m == "BTC" and t >= CUT + 5400)]
    store.add(rows, "test")
    out = rounds.outcome(CFG, store, CUT, 7200)
    assert out["move"][CFG.markets.index("BTC")] is None and out["counted"] == 57
    assert rounds.outcome(CFG, store, CUT, 1800)["counted"] == 58


def test_a_first_round_that_failed_early_still_counts(tmp_path):
    (tmp_path / "rounds").mkdir()
    files.Ledger(tmp_path / "ledger.jsonl").append(event="failed", round=config.stamp(CUT), why="feed")
    s = rounds.coverage(CFG, tmp_path, CUT + 7200 + CFG.deadline)
    assert (s["rounds"], s["complete"], s["missed_in_a_row"]) == (2, 0, 2)


def test_coverage_counts_whole_rounds_and_notices_silence(tmp_path):
    (tmp_path / "rounds").mkdir()
    led = files.Ledger(tmp_path / "ledger.jsonl")

    def put(cut, lanes, at):
        led.append(event="opened", round=config.stamp(cut), cutoff=cut, markets=58)
        for lane in lanes:
            led.append(event="posted", round=config.stamp(cut), lane=lane, at=at)

    put(CUT, CFG.lane_ids, CUT + 90)
    put(CUT + 7200, CFG.lane_ids[:9], CUT + 7290)
    put(CUT + 14400, CFG.lane_ids, CUT + 14400 + CFG.deadline + 1)  # late posts do not count
    s = rounds.coverage(CFG, tmp_path, CUT + 4 * 7200 + CFG.deadline)
    assert s["since"] == config.stamp(CUT)
    assert (s["rounds"], s["complete"], s["missed_in_a_row"]) == (5, 1, 4)
    assert s["lanes"][CFG.lane_ids[0]] == 2 and s["lanes"][CFG.lane_ids[9]] == 1


def history(tmp_path, *results):
    """A ledger with one entry per scheduled round: 'good', 'crash' (failed at once), 'killed' (opened, then silence)."""
    (tmp_path / "rounds").mkdir(exist_ok=True)
    led = files.Ledger(tmp_path / "ledger.jsonl")
    for i, r in enumerate(results):
        cut = CUT + i * 7200
        if r != "crash":
            led.append(event="opened", round=config.stamp(cut), cutoff=cut, markets=58)
        if r == "crash":
            led.append(event="failed", round=config.stamp(cut), why="x")
        if r == "good":
            for lane in CFG.lane_ids:
                led.append(event="posted", round=config.stamp(cut), lane=lane, at=cut + 70)
    return CUT + (len(results) - 1) * 7200


@pytest.mark.parametrize("results,after,streak", [
    (("good", "crash"), 25, 1), (("good", "crash", "crash"), 25, 2),  # known at once, not two hours later
    (("good", "killed", "killed"), 331, 2), (("crash", "crash", "good"), 75, 0),  # a good round ends the streak at once
])
def test_the_streak_is_right_the_moment_a_round_ends(tmp_path, results, after, streak):
    last = history(tmp_path, *results)
    s = rounds.coverage(CFG, tmp_path, last + after)
    assert s["missed_in_a_row"] == streak and s["rounds"] == len(results)


def test_a_hole_in_the_feed_stops_a_round_and_voids_an_outcome(site, monkeypatch, tmp_path):
    class Lagging(Feed):  # five markets keep going on the backup feed; the rest went silent 25 minutes ago
        def update(self, store, markets, end, give_up_at=None):
            super().update(store, markets[:5], end)
            store.add([(m, t, 100.0, 1) for m in markets[5:] for t in range(CUT - 86400, CUT - 1500, 300)], "test")

    workers(monkeypatch, Clock(CUT + 20))
    with pytest.raises(rounds.RoundRefused, match="hole"):
        rounds.run(CFG, site, Lagging(), CUT, Clock(CUT + 20))
    store = BarStore(tmp_path / "other.sqlite3")
    store.add([(m, t, 100.0, 1) for m in CFG.markets for t in range(CUT - 3600, CUT + 7200, 300) if t < CUT + 5700], "test")
    out = rounds.outcome(CFG, store, CUT, 7200)
    assert out["hole"] and out["counted"] == 0
    assert rounds.outcome(CFG, store, CUT, 1800) | {"move": 0} == {"move": 0, "counted": 58, "hole": False}


def test_an_outcome_file_cut_short_by_a_crash_is_written_again(tmp_path):
    folder = tmp_path / "rounds" / config.stamp(CUT)
    folder.mkdir(parents=True)
    (folder / "outcome.json").write_text("")
    store = BarStore(tmp_path / "bars.sqlite3")
    Feed().update(store, CFG.markets, CUT + 7200)
    assert rounds.settle(CFG, tmp_path, store) == 5
    assert rounds.outcomes_due(CFG, tmp_path, CUT + 7200 + 7200 + CFG.deadline) == (5, 5, 0)


def test_a_post_whose_write_stalls_past_the_deadline_does_not_count(site, monkeypatch, tmp_path):
    clock = Clock(CUT + 20)
    workers(monkeypatch, clock)
    real = files.Ledger.append

    def slow(self, **f):
        if f.get("lane") == "har-x":
            clock.t = CUT + CFG.deadline + 1
            f["at"] = clock.t
        return real(self, **f)

    monkeypatch.setattr(files.Ledger, "append", slow)
    r = rounds.run(CFG, site, Feed(), CUT, clock)
    assert "har-x" in r["failed"] and r["posted"] == 0
    s = rounds.coverage(CFG, tmp_path, CUT + CFG.deadline + 5)
    assert s["complete"] == 0 and s["lanes"]["har-x"] == 0


class Guest:
    id, wait_seconds, weights = "ours", 150, "w"

    def __init__(self, mode):
        self.mode = mode

    def collect(self, path, cutoff, cfg):
        if self.mode == "broken":
            raise OSError("share is gone")
        if self.mode == "ready":
            q = np.sort(np.random.default_rng(1).standard_normal((58, len(CFG.horizons), 5)), axis=-1)
            files.write_forecast(path, lane=self.id, cutoff=cutoff, markets=cfg.markets, horizons=cfg.horizons, levels=LEVELS, quantiles=q)
        return self.mode == "ready"


@pytest.mark.parametrize("mode,event", [("ready", "posted"), ("broken", "missed"), ("silent", "missed")])
def test_a_guest_is_recorded_but_never_decides_whether_a_round_is_complete(site, monkeypatch, tmp_path, mode, event):
    clock = Clock(CUT + 20)
    workers(monkeypatch, clock)
    monkeypatch.setattr(rounds.time, "sleep", lambda s: setattr(clock, "t", clock.t + 5))
    r = rounds.run(CFG, site, Feed(), CUT, clock, guests=[Guest(mode)])
    assert r["posted"] == 10 and not r["failed"]
    mine = [e for e in files.Ledger(tmp_path / "ledger.jsonl").verify() if e.get("lane") == "ours"]
    assert [e["event"] for e in mine] == [event] and (event == "missed" or (mine[0]["guest"] and mine[0]["inputs"] is None))
    s = rounds.coverage(CFG, tmp_path, CUT + 200)
    assert (s["rounds"], s["complete"]) == (1, 1) and "ours" not in s["lanes"]
