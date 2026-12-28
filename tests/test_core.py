import json
import math
import threading
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from mwbench import config, files, regression, rivals, score
from mwbench.store import BarStore, carry, last_price_bars, panel_sha256

ROOT = Path(__file__).resolve().parents[1]
CFG = config.load()


def fake_panel(bars=9000, seed=0, end=1798070400):
    """Prices for all 58 markets that move together a little, with some bars that never traded."""
    rng = np.random.default_rng(seed)
    n = len(CFG.markets)
    r = 0.001 * (0.6 * rng.standard_t(5, (bars, 1)) + 0.8 * rng.standard_t(5, (bars, n)))
    c = 100 * np.exp(np.cumsum(r, axis=0))
    c[rng.random((bars, n)) < 0.03] = np.nan
    c[-1] = 100 * np.exp(r.sum(axis=0))
    return end - CFG.bar * np.arange(bars, 0, -1), c


# --- prices -----------------------------------------------------------------------------------------

def test_a_trade_on_the_boundary_belongs_to_the_next_bar():
    got = last_price_bars(np.array([299_999, 300_000, 599_999]), np.array([1.0, 2.0, 3.0]), 300)
    assert got == [(0, 1.0, 1), (300, 3.0, 2)]


def test_trades_out_of_order_still_give_the_last_price():
    assert last_price_bars(np.array([5_000, 1_000, 9_000]), np.array([5.0, 1.0, 9.0]), 300) == [(0, 9.0, 3)]


def test_first_price_stored_is_final_and_changes_are_logged(tmp_path):
    s = BarStore(tmp_path / "b.sqlite3")
    assert s.add([("BTC", 300, 10.0, 1)], "a") == 1
    assert s.add([("BTC", 300, 10.0 * (1 + 1e-15), 1), ("BTC", 600, 11.0, 1)], "b") == 1
    assert s.db.execute("SELECT count(*) FROM revisions").fetchone()[0] == 0  # rounding is not a change
    s.add([("BTC", 300, 10.5, 1)], "c")
    assert s.closes(("BTC",), 900, 3)[1][:, 0].tolist()[1:] == [10.0, 11.0]
    assert s.db.execute("SELECT kept, later FROM revisions").fetchall() == [(10.0, 10.5)]


def test_the_store_never_returns_a_bar_that_closed_after_the_cutoff(tmp_path):
    s = BarStore(tmp_path / "b.sqlite3")
    s.add([("BTC", t, 1.0 + t, 1) for t in range(0, 3000, 300)], "a")
    times, c = s.closes(("BTC",), 1500, 4)
    assert times.tolist() == [300, 600, 900, 1200] and times[-1] + 300 == 1500
    assert c[:, 0].tolist() == [301.0, 601.0, 901.0, 1201.0]
    with pytest.raises(ValueError):
        s.closes(("BTC",), 1501, 4)


def test_carry_tracks_age_and_leaves_unknown_markets_blank():
    filled, age = carry(np.array([[np.nan, np.nan], [2.0, np.nan], [np.nan, np.nan]]))
    assert np.isnan(filled[0, 0]) and filled[1:, 0].tolist() == [2.0, 2.0] and age[1:, 0].tolist() == [0, 1]
    assert np.isnan(filled[:, 1]).all() and (age[:, 1] > 10**8).all()


# --- baselines --------------------------------------------------------------------------------------

@pytest.mark.parametrize("when,slot", [
    ("2026-12-23T14:30:00Z", 19), ("2026-07-22T13:30:00Z", 19),  # 9:30 AM in winter and summer
    ("2026-12-26T05:00:00Z", 48), ("2026-12-27T05:00:00Z", 96), ("2026-12-28T04:59:00Z", 143), ("2026-12-28T05:00:00Z", 0),
])
def test_new_york_clock(when, slot):
    assert regression.clock_slot(np.array([config.parse_time(when) // 300 * 300]))[0] == slot


def test_features_at_an_earlier_time_ignore_everything_after_it():
    t, c = fake_panel()
    profile = {k: list(np.linspace(0.5, 1.5, 144)) for k in ("crypto", "equity", "commodity")}
    full = regression.Panel(t, c, CFG.classes, profile).features(np.array([5000]))
    cut = regression.Panel(t[:5000], c[:5000], CFG.classes, profile).features(np.array([5000]))
    np.testing.assert_allclose(full, cut, rtol=1e-9)


def test_a_rival_runs_only_on_the_pinned_release(tmp_path):
    import hashlib
    folder = tmp_path / "hub" / "models--a--b"
    (folder / "refs").mkdir(parents=True), (folder / "snapshots" / "r1").mkdir(parents=True)
    (folder / "refs" / "main").write_text("r1")
    for name in ("model.safetensors", "config.json"):
        (folder / "snapshots" / "r1" / name).write_text(name)
    pin = {"repo": "a/b", "revision": "r1", "weights_sha256": hashlib.sha256(b"model.safetensors").hexdigest(), "config_sha256": hashlib.sha256(b"config.json").hexdigest()}
    rivals.check_weights(tmp_path, pin)
    (folder / "refs" / "main").write_text("r2")
    with pytest.raises(RuntimeError):
        rivals.check_weights(tmp_path, pin)
    (folder / "refs" / "main").write_text("r1")
    (folder / "snapshots" / "r1" / "config.json").write_text("changed")
    with pytest.raises(RuntimeError):
        rivals.check_weights(tmp_path, pin)


@pytest.mark.parametrize("lane", ["har-x", "har-x-clock"])
def test_regression_forecast_is_complete_ordered_and_repeatable(lane):
    t, c = fake_panel()
    coef = regression.load(ROOT / "regression.json")["lanes"][lane]
    a, b = (regression.forecast(t, c, CFG.classes, coef, CFG.steps, CFG.levels, CFG.draws, 7, CFG.bar) for _ in range(2))
    assert np.array_equal(a["quantiles"], b["quantiles"]) and np.array_equal(a["draws"], b["draws"])
    assert np.isfinite(a["quantiles"]).all() and (np.diff(a["quantiles"], axis=-1) > 0).all()
    width = a["quantiles"][:, :, -5] - a["quantiles"][:, :, 4]
    assert (np.diff(width, axis=1) > 0).all()  # risk grows with the horizon
    spread = a["draws"].std(axis=0) / width
    assert 0.2 < np.median(spread) < 0.8  # the joint draws and the quantiles describe the same risk
    corr = np.corrcoef(a["draws"][:, :, 1].T)[np.triu_indices(58, 1)].mean()
    assert 0.15 < corr < 0.6


# --- rivals -----------------------------------------------------------------------------------------

def test_rival_input_is_the_log_price_relative_to_the_last_trade():
    c = np.array([[9.0, np.nan], [10.0, np.nan], [np.nan, np.nan]])
    x, active = rivals.context(c, 3)
    assert active.tolist() == [True, False] and x.dtype == np.float32
    np.testing.assert_allclose(x[0], [math.log(0.9), 0.0, np.nan], rtol=1e-6)
    assert rivals.context(np.vstack([c, c]), 3)[0].shape == (1, 3)
    with pytest.raises(ValueError):
        rivals.context(c, 4)


def test_day_ahead_request_cannot_change_the_two_hour_answer():
    calls = []

    def run(x, steps):
        calls.append(steps)
        return np.array([0.1, 0.5, 0.9]), np.arange(steps * 3).reshape(1, steps, 3).repeat(len(x), 0) + 1000.0 * (steps > 24)

    _, q = rivals.forecast(run, np.ones((300, 2)), 288, (6, 24, 288))
    assert calls == [24, 288]
    assert q[0].tolist() == [[15, 16, 17], [69, 70, 71], [1861, 1862, 1863]]


# --- scores -----------------------------------------------------------------------------------------

def test_crps_matches_the_exact_value_for_a_normal_forecast():
    levels = np.arange(1, 1000) / 1000
    q = stats.norm.ppf(levels)
    for y in (0.0, 0.7, -2.0):
        exact = y * (2 * stats.norm.cdf(y) - 1) + 2 * stats.norm.pdf(y) - 1 / math.sqrt(math.pi)
        assert score.crps(score.even_draws(levels, q[None]), np.array([y]))[0] == pytest.approx(exact, rel=2e-3)


@pytest.mark.parametrize("levels", [[.05, .1, .25, .5, .75, .9, .95], [i / 10 for i in range(1, 10)], [.01, .05, *(i / 20 for i in range(2, 19)), .95, .99]])
@pytest.mark.parametrize("shape", [stats.norm, stats.t(5), stats.laplace])
def test_giving_few_points_costs_a_forecaster_almost_nothing(levels, shape):
    y = shape.ppf((np.arange(4000) + 0.5) / 4000)
    full, few = shape.ppf(score.GRID), score.even_draws(np.array(levels), shape.ppf(levels)[None])[0]
    assert score.crps(np.tile(few, (4000, 1)), y).mean() == pytest.approx(score.crps(np.tile(full, (4000, 1)), y).mean(), rel=4e-3)


def test_the_honest_forecast_scores_best():
    y = np.random.default_rng(1).standard_normal(4000)
    levels = np.array(CFG.levels)
    mean = {s: score.crps(np.repeat(score.even_draws(levels, s * stats.norm.ppf(levels)[None]), 4000, 0), y).mean() for s in (0.7, 1.0, 1.4)}
    assert mean[1.0] < mean[0.7] and mean[1.0] < mean[1.4]


def test_joint_score_rewards_the_right_co_movement():
    rng = np.random.default_rng(2)
    n, rho = 12, 0.8
    root = np.linalg.cholesky(np.full((n, n), rho) + (1 - rho) * np.eye(n))
    right, wrong = rng.standard_normal((512, n)) @ root.T, rng.standard_normal((512, n))
    ys = rng.standard_normal((200, n)) @ root.T
    s = np.ones(n)
    assert np.mean([score.variogram(right, y, s) for y in ys]) < np.mean([score.variogram(wrong, y, s) for y in ys])
    d = np.sort(rng.standard_normal((n, 256)), axis=1)
    borrowed = score.linked(d, right)
    np.testing.assert_allclose(np.sort(borrowed, axis=0).T, d)  # each market's own forecast is unchanged
    assert np.corrcoef(borrowed.T)[0, 1] > 0.6 > abs(np.corrcoef(score.unlinked(d, 3).T)[0, 1])


def test_false_alarms_stay_near_five_percent_even_with_overlapping_days():
    rng = np.random.default_rng(5)
    day = np.repeat(np.arange(60), 12)
    hits = []
    for _ in range(1500):
        steps = rng.standard_normal(60 * 12 + 11)
        hits.append(score.paired(np.convolve(steps, np.ones(12), "valid"), day, block=3)["p"] < 0.05)
    assert 0.03 < np.mean(hits) < 0.075


def test_no_score_before_the_season():
    with pytest.raises(score.SeasonClosed):
        score.require_season(CFG, 1798070400)


# --- ledger ----------------------------------------------------------------------------------------

def test_ledger_detects_edits_and_deletions(tmp_path):
    led = files.Ledger(tmp_path / "l.jsonl")
    threads = [threading.Thread(target=lambda i=i: led.append(event="posted", lane=str(i))) for i in range(20)]
    [t.start() for t in threads], [t.join() for t in threads]
    assert [e["seq"] for e in led.verify()] == list(range(20))
    lines = led.path.read_text().splitlines()
    for bad in (lines[:5] + [lines[5].replace('"lane": "', '"lane": "9')] + lines[6:], lines[:5] + lines[6:]):
        led.path.write_text("\n".join(bad) + "\n")
        with pytest.raises(ValueError):
            led.verify()


def test_ledger_survives_a_half_written_line(tmp_path):
    led = files.Ledger(tmp_path / "l.jsonl")
    led.append(event="opened")
    with open(led.path, "ab") as f:
        f.write(b'{"seq": 1, "ev')
    led.append(event="posted")
    assert [e["event"] for e in led.verify()] == ["opened", "repaired", "posted"]
    assert [p.read_bytes() for p in tmp_path.glob("*.torn-*")] == [b'{"seq": 1, "ev']


def test_panel_fingerprint_changes_with_any_price():
    t, c = fake_panel(50)
    d = c.copy()
    d[10, 3] = 1.0
    assert panel_sha256(t, c) == panel_sha256(t.copy(), c.copy()) != panel_sha256(t, d)


# --- rules and hygiene -----------------------------------------------------------------------------

def test_rules_are_consistent():
    assert len(CFG.markets) == 58 and len(CFG.lanes) == 10 and CFG.deadline < min(CFG.horizons)
    assert CFG.season_start is None
    raw = json.loads((ROOT / "bench.json").read_text())
    for lane in raw["lanes"]:
        assert lane["kind"] == "regression" or lane["model"] in raw["models"]
    assert not any("timesfm" in json.dumps(x).lower() for x in raw["lanes"])  # its licence is non-commercial


def test_public_files_contain_no_local_paths_or_private_ips():
    forbidden = ["/home/", "/Users/", "/mnt/", "10.0.0.", "192.168."]
    for path in [*(ROOT / "src").rglob("*.py"), *(ROOT / "tests").glob("*.py"), ROOT / "bench.json", ROOT / "regression.json"]:
        if path.name == "test_core.py":
            continue
        text = path.read_text()
        assert not [w for w in forbidden if w in text], path.name
