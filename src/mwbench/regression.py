"""The two baselines: HAR-X, and HAR-X that knows the New York clock.

Each market's risk over the next h bars is a log-linear blend of how much it moved over the last hour,
day and week, plus how stressed its class and the whole panel are. Returns are Student-t. The clock
version first divides out the usual time-of-day pattern and puts it back for the bars being forecast.
Coefficients are fitted once, before the season, and shipped in regression.json.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy import stats

from .store import carry

HOUR, DAY, WEEK = 12, 288, 2016  # bars
FLOOR = 1e-8  # (1 bp)^2 per bar: a market that did not trade is quiet, not riskless
SLOTS = 144  # half-hours: weekday 0-47, Saturday 48-95, Sunday 96-143
FEATURES = ("one", "hour", "day", "week", "class_stress", "panel_stress")
NEW_YORK = ZoneInfo("America/New_York")
COPULA_DF = 6.0
CORR_BLOCK, CORR_HALF_LIFE, CORR_SHRINK = 6, 5 * DAY, 0.10


def clock_slot(bar_open: np.ndarray) -> np.ndarray:
    """New York half-hour of each bar, with separate Saturday and Sunday patterns."""
    bar_open = np.asarray(bar_open, dtype=np.int64)
    hours, inverse = np.unique(bar_open // 3600, return_inverse=True)
    base = np.empty(len(hours), dtype=np.int64)
    for i, h in enumerate(hours):  # New York is always a whole number of hours from UTC
        local = datetime.fromtimestamp(int(h) * 3600, timezone.utc).astimezone(NEW_YORK)
        kind = max(0, local.weekday() - 4)
        base[i] = kind * 48 + local.hour * 2
    return base[inverse] + (bar_open % 3600) // 1800


class Panel:
    """Prices known at the cut-off, with running sums so features can be read at any earlier time too."""

    def __init__(self, times: np.ndarray, closes: np.ndarray, classes: tuple[str, ...], profile: dict | None):
        self.times, self.classes = np.asarray(times), np.asarray(classes)
        filled, self.age = carry(closes)
        self.logp = np.log(filled)
        r = np.diff(self.logp, axis=0, prepend=self.logp[:1])
        self.known = np.isfinite(self.logp)
        self.first = np.where(self.known.any(axis=0), self.known.argmax(axis=0), len(times))
        self.r = np.where(np.isfinite(r), r, 0.0)
        self.usual = self.pattern(self.times, profile)
        self.sum = np.vstack([np.zeros(len(self.classes)), np.cumsum(self.r**2 / self.usual, axis=0)])

    def pattern(self, bar_open: np.ndarray, profile: dict | None) -> np.ndarray:
        """Usual variance of each bar relative to an average bar, [bars, markets]."""
        if profile is None:
            return np.ones((len(bar_open), len(self.classes)))
        table = np.array([profile[c] for c in self.classes])
        return table[:, clock_slot(bar_open)].T

    def variance(self, cut: np.ndarray, bars: int) -> np.ndarray:
        """Average clock-adjusted variance per bar over the `bars` before each cut, [cuts, markets]."""
        lo = np.maximum(cut[:, None] - bars, self.first[None, :] + 1)
        width = np.maximum(cut[:, None] - lo, 1)
        lo = np.minimum(lo, cut[:, None])
        return np.maximum((self.sum[cut] - np.take_along_axis(self.sum, lo, axis=0)) / width, FLOOR)

    def features(self, cut: np.ndarray) -> np.ndarray:
        """Log-risk features using only bars before each cut, [cuts, markets, features]."""
        cut = np.asarray(cut)
        hour, day, week = (np.log(self.variance(cut, k)) for k in (HOUR, DAY, WEEK))
        live = (cut[:, None] - self.first[None, :]) > DAY
        stress = np.where(live, hour - week, np.nan)
        class_stress = np.zeros_like(hour)
        for c in np.unique(self.classes):
            m = self.classes == c
            class_stress[:, m] = _mean(stress[:, m])[:, None]
        panel_stress = np.broadcast_to(_mean(np.where(live, day - week, np.nan))[:, None], hour.shape)
        return np.stack([np.ones_like(hour), hour, day, week, class_stress, panel_stress], axis=-1)


def _mean(x: np.ndarray) -> np.ndarray:
    n = np.isfinite(x).sum(axis=1)
    return np.where(n > 0, np.nansum(x, axis=1) / np.maximum(n, 1), 0.0)


def scales(panel: Panel, coef: dict, end: int, steps: tuple[int, ...], bar: int) -> tuple[np.ndarray, np.ndarray]:
    """Student-t scale and degrees of freedom for each market and horizon at the panel's end."""
    x = panel.features(np.array([len(panel.times)]))[0]
    s, df = np.empty((len(panel.classes), len(steps))), np.empty((len(panel.classes), len(steps)))
    for h, k in enumerate(steps):
        ahead = panel.pattern(end + bar * np.arange(k), coef["profile"]).mean(axis=0)
        for c in np.unique(panel.classes):
            m, fit = panel.classes == c, coef["fit"][c][str(k)]
            s[m, h] = np.exp(0.5 * (x[m] @ np.array(fit["b"]) + np.log(ahead[m]) + np.log(k)))
            df[m, h] = fit["df"]
    return s, df


def correlation(panel: Panel) -> np.ndarray:
    """How markets have been moving together: half-hour moves, half the weight on the last five days."""
    n = len(panel.times) // CORR_BLOCK
    tail = n * CORR_BLOCK
    moves = panel.r[-tail:].reshape(n, CORR_BLOCK, -1).sum(axis=1)
    usual = panel.usual[-tail:].reshape(n, CORR_BLOCK, -1).sum(axis=1)
    known = (len(panel.times) - tail + np.arange(n)[:, None] * CORR_BLOCK) > panel.first[None, :]
    z = np.where(known, moves / np.sqrt(usual), 0.0)
    z = z / np.maximum(np.sqrt((z**2).sum(axis=0) / np.maximum(known.sum(axis=0), 1)), 1e-12)
    z = np.clip(z, -5.0, 5.0)  # one jump should not set a month of correlation
    w = np.exp2(-(n - 1 - np.arange(n)) * CORR_BLOCK / CORR_HALF_LIFE)
    c = (z * w[:, None]).T @ z
    d = np.sqrt(np.maximum(np.diag(c), 1e-12))
    c = (1.0 - CORR_SHRINK) * c / np.outer(d, d)
    np.fill_diagonal(c, 1.0)
    return c


def forecast(times, closes, classes, coef: dict, steps, levels, draws: int, seed: int, bar: int) -> dict:
    """Quantiles [markets, horizons, levels] and joint draws [draws, markets, horizons] of the log price change."""
    panel = Panel(times, closes, classes, coef["profile"])
    end = int(times[-1]) + bar
    s, df = scales(panel, coef, end, steps, bar)
    q = s[:, :, None] * stats.t.ppf(np.asarray(levels)[None, None, :], df[:, :, None])
    root = np.linalg.cholesky(correlation(panel))
    rng = np.random.default_rng(seed)
    out = np.empty((draws, len(classes), len(steps)))
    for h in range(len(steps)):  # each horizon is scored on its own, so draws are not linked across horizons
        g = rng.standard_normal((draws, len(classes))) @ root.T
        t = g / np.sqrt(rng.chisquare(COPULA_DF, size=(draws, 1)) / COPULA_DF)
        out[:, :, h] = s[:, h] * stats.t.ppf(np.clip(stats.t.cdf(t, COPULA_DF), 1e-9, 1 - 1e-9), df[:, h])
    dead = ~panel.known[-1]
    q[dead], out[:, dead] = np.nan, np.nan
    return {"quantiles": q, "draws": out}


def load(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())
