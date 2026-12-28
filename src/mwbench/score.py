"""Proper scores. Lower is better for all of them. Rounds before the season start are never scored."""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

DRAWS = 256
GRID = (np.arange(DRAWS) + 0.5) / DRAWS


class SeasonClosed(RuntimeError):
    """The official clock has not started, or the round came before it did."""


def require_season(cfg, cutoff: int) -> None:
    if cfg.season_start is None:
        raise SeasonClosed("no season start is set; shakedown rounds are recorded but never scored")
    if cutoff < cfg.season_start:
        raise SeasonClosed("this round came before the season start and is never scored")


def even_draws(levels: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """256 evenly spaced draws from quantiles [..., Q], joined up and extended on a Student-t(5) scale.
    Joining them with straight lines in probability instead would cost a forecaster that gives only seven points about 1.5%."""
    q = np.asarray(quantiles, float)
    flat, at, z = q.reshape(-1, q.shape[-1]), stats.t.ppf(np.asarray(levels, float), 5.0), stats.t.ppf(GRID, 5.0)
    out = np.array([np.interp(z, at, row) for row in flat])
    lo, hi = z < at[0], z > at[-1]
    out[:, lo] = flat[:, :1] + np.maximum(flat[:, 1:2] - flat[:, :1], 0.0) / (at[1] - at[0]) * (z[lo] - at[0])
    out[:, hi] = flat[:, -1:] + np.maximum(flat[:, -1:] - flat[:, -2:-1], 0.0) / (at[-1] - at[-2]) * (z[hi] - at[-1])
    return out.reshape(q.shape[:-1] + (DRAWS,))


def crps(draws: np.ndarray, y: np.ndarray) -> np.ndarray:
    """CRPS for outcomes [...] from evenly spaced draws [..., S]: the average miss, less credit for honest spread.
    Dividing by s^2 is right for evenly spaced draws; s(s-1) would be right for random ones."""
    x = np.sort(draws, axis=-1)
    s = x.shape[-1]
    spread = (x * (2.0 * np.arange(1, s + 1) - s - 1)).sum(axis=-1) / s**2
    return np.abs(x - np.asarray(y)[..., None]).mean(axis=-1) - spread


def unlinked(draws: np.ndarray, seed: int) -> np.ndarray:
    """[S, markets] joint draws for a lane that only gave single-market quantiles: markets move independently."""
    rng = np.random.default_rng(seed)
    return np.stack([row[rng.permutation(row.size)] for row in draws], axis=1)


def linked(draws: np.ndarray, joint: np.ndarray) -> np.ndarray:
    """Give single-market draws [markets, S] the ordering of another lane's joint draws [S, markets]."""
    s = draws.shape[1]
    rank = np.argsort(np.argsort(joint[:s], axis=0, kind="stable"), axis=0, kind="stable")
    return np.take_along_axis(np.sort(draws, axis=1).T, rank, axis=0)


def variogram(joint: np.ndarray, y: np.ndarray, scale: np.ndarray, p: float = 0.5) -> float:
    """How wrong the forecast is about the gaps between markets, over every pair, in units of usual moves."""
    a = len(y)
    if a < 2:
        raise ValueError("variogram requires at least two markets")
    scale = np.asarray(scale, dtype=float)
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError("variogram scale must be finite and positive")
    x, y = joint / scale, y / scale
    real = np.abs(y[:, None] - y[None, :]) ** p
    mean = np.zeros_like(real)
    for part in np.array_split(x, max(1, len(x) // 64)):
        mean += (np.abs(part[:, :, None] - part[:, None, :]) ** p).sum(axis=0)
    return float(((real - mean / len(x)) ** 2).sum() / (a * (a - 1)))


def paired(diff: np.ndarray, day: np.ndarray, block: int = 1) -> dict:
    """Average difference between two lanes, with its uncertainty taken from whole blocks of days, not single rounds.
    Day-ahead windows overlap the next day's, so they need longer blocks (three days or more)."""
    label = (day - day.min()) // block
    means = np.array([diff[label == k].mean() for k in np.unique(label)])
    n = len(means)
    se = means.std(ddof=1) / math.sqrt(n) if n > 1 else float("nan")
    t = float(means.mean() / se) if n > 1 and se > 0 else float("nan")
    p = float(2 * stats.t.sf(abs(t), n - 1)) if n > 1 else float("nan")
    return {"mean": float(diff.mean()), "block_mean": float(means.mean()), "se": float(se), "t": t, "p": p, "blocks": n}
