"""Fit the baselines once on past prices. Run before the season; the live lane only reads the result."""
from __future__ import annotations

import numpy as np
from scipy import optimize, special

from .regression import DAY, FEATURES, SLOTS, WEEK, Panel, clock_slot


def clock_profile(times: np.ndarray, closes: np.ndarray, classes: tuple[str, ...], end: int) -> dict:
    """Usual variance of each New York half-hour, relative to that market's own last week."""
    p = Panel(times[:end], closes[:end], classes, None)
    cut = np.arange(DAY, end)
    ratio = np.minimum(p.r[cut] ** 2 / p.variance(cut, WEEK), 50.0)
    ratio[(cut[:, None] - p.first[None, :]) < 2 * DAY] = np.nan
    slot = clock_slot(times[:end])[cut]
    out = {}
    for c in np.unique(p.classes):
        r = ratio[:, p.classes == c]
        n = np.isfinite(r).sum(axis=1)
        m = np.where(n > 0, np.nansum(r, axis=1) / np.maximum(n, 1), np.nan)
        ok = np.isfinite(m)
        total = np.bincount(slot[ok], weights=m[ok], minlength=SLOTS)
        count = np.bincount(slot[ok], minlength=SLOTS)
        f = (total + 36.0) / (count + 36.0)  # as if one ordinary week-day's worth of average bars were added
        for k in range(3):
            day = f[k * 48 : k * 48 + 48]
            f[k * 48 : k * 48 + 48] = np.convolve(np.r_[day[-1], day, day[0]], [0.25, 0.5, 0.25], mode="valid")
        f /= np.average(f, weights=np.repeat([5.0, 1.0, 1.0], 48))
        out[str(c)] = [round(float(v), 5) for v in f]
    return out


def _fit(x: np.ndarray, offset: np.ndarray, y: np.ndarray) -> dict:
    """Maximum-likelihood Student-t scale regression: y ~ exp((x b + offset)/2) * t(df)."""
    ly2 = np.log(np.maximum(y * y, 1e-14))

    def loss(theta):
        b, nu = theta[:-1], 2.0 + np.exp(theta[-1])
        v = x @ b + offset
        z2 = np.exp(np.clip(ly2 - v, -60, 60))
        tail = np.log1p(z2 / nu)
        const = special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(nu)
        nll = 0.5 * v + 0.5 * (nu + 1) * tail - const
        w = (nu + 1) * z2 / (nu + z2)
        gb = x.T @ (0.5 - 0.5 * w) / len(y)
        dconst = 0.5 * special.digamma((nu + 1) / 2) - 0.5 * special.digamma(nu / 2) - 0.5 / nu
        gnu = np.mean(0.5 * tail - 0.5 * w / nu - dconst)
        return nll.mean(), np.r_[gb, gnu * (nu - 2.0)]

    start = np.r_[0.0, 0.2, 0.4, 0.3, 0.0, 0.0, np.log(3.0)]
    r = optimize.minimize(loss, start, jac=True, method="L-BFGS-B", bounds=[(None, None)] * 6 + [(-1.5, 3.5)])
    if not r.success:
        raise RuntimeError(f"fit failed: {r.message}")
    return {"b": [round(float(v), 6) for v in r.x[:-1]], "df": round(float(2 + np.exp(r.x[-1])), 4), "n": len(y)}


def fit(times, closes, classes, steps, *, end: int, clock: bool, stale_bars: int, every: int = 6) -> dict:
    """Fit on cut-offs whose whole forecast window ends by bar `end`."""
    profile = clock_profile(times, closes, classes, end) if clock else None
    p = Panel(times[:end], closes[:end], classes, profile)
    out: dict = {}
    for k in steps:
        cut = np.arange(DAY * 2, end - k + 1, every if k < DAY else every * 4)
        x = p.features(cut)
        y = p.logp[cut + k - 1] - p.logp[cut - 1]
        ahead = np.vstack([np.zeros(len(p.classes)), np.cumsum(p.usual, axis=0)])
        offset = np.log((ahead[cut + k] - ahead[cut]) / k) + np.log(k)
        ok = (
            np.isfinite(y)
            & (p.age[cut - 1] < stale_bars)
            & (p.age[cut + k - 1] < min(stale_bars, k))
            & ((cut[:, None] - p.first[None, :]) >= WEEK)
        )
        for c in np.unique(p.classes):
            m = ok & (p.classes == c)[None, :]
            if m.sum() < 500:
                raise ValueError(f"too little history to fit {c} at {k} bars")
            out.setdefault(str(c), {})[str(k)] = _fit(x[m], offset[m], y[m])
    return {"features": list(FEATURES), "profile": profile, "fit": out}
