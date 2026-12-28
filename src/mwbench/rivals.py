"""Adapters for open-weight forecasters, used exactly as published: no fine-tuning, no extra inputs.

Each sees every market's log price up to the cut-off, relative to its last trade, and returns quantiles
of the log price change. None of them says how markets move together, so they supply no joint draws.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


def context(closes: np.ndarray, bars: int) -> tuple[np.ndarray, np.ndarray]:
    """Relative log prices [active markets, bars] (NaN where nothing traded) and the active mask."""
    tail = closes[-bars:]
    if len(tail) < bars:
        raise ValueError(f"need {bars} bars of history, have {len(tail)}")
    seen = np.isfinite(tail)
    active = seen.any(axis=0)
    last = np.where(active, len(tail) - 1 - np.argmax(seen[::-1], axis=0), 0)
    anchor = tail[last, np.arange(tail.shape[1])]
    x = (np.log(tail) - np.log(anchor)[None, :])[:, active].T
    return x.astype(np.float32), active


def check_weights(models_dir: str | Path, pin: dict) -> None:
    """Refuse to run unless the release the libraries will load is the pinned one, file for file."""
    folder = Path(models_dir) / "hub" / ("models--" + pin["repo"].replace("/", "--"))
    if (folder / "refs" / "main").read_text().strip() != pin["revision"]:
        raise RuntimeError(f"{pin['repo']}: another release is selected on this machine")
    for name, wanted in (("model.safetensors", pin["weights_sha256"]), ("config.json", pin["config_sha256"])):
        with open(folder / "snapshots" / pin["revision"] / name, "rb") as f:
            found = hashlib.file_digest(f, "sha256").hexdigest()
        if found != wanted:
            raise RuntimeError(f"{pin['repo']}: {name} is {found[:12]}, expected {wanted[:12]}")


def load(kind: str, repo: str, device: str = "cpu"):
    """A function (context, steps) -> (levels [Q], quantiles [markets, steps, Q]). Live rounds always run on the CPU."""
    import torch

    if kind == "chronos3":
        from chronos import Chronos3Pipeline

        pipe = Chronos3Pipeline.from_pretrained(repo, device_map=device, dtype=torch.float32, local_files_only=True)
        levels = np.asarray(pipe.quantiles, dtype=np.float64)

        def run(x, steps):
            out = pipe.predict(
                torch.from_numpy(x)[None], prediction_length=steps, context_length=x.shape[1], batch_size=128,
                cross_learning=False, symmetric_averaging=True, context_upsampling=True,
                clip_nonnegative=False, snap_integers=False, nan_context_fallback="zero",
            )[0]
            return levels, out.float().cpu().numpy().transpose(0, 2, 1)

    elif kind == "timestral":
        from timestral import TimestralForecaster

        model = TimestralForecaster.from_pretrained(repo, device=device, local_files_only=True)

        def run(x, steps):
            out = model.forecast(
                x[None], prediction_length=steps, observation_mask=np.isfinite(x)[None],
                symmetric_averaging=True, clip_nonnegative=False,
            )
            def here(v):
                return v.detach().float().cpu() if torch.is_tensor(v) else v
            return np.asarray(here(out.quantile_levels), dtype=np.float64), np.asarray(here(out.quantiles), dtype=np.float32)[0]

    elif kind == "tirex2":
        from tirex2 import TimeseriesType, load_model

        model = load_model(
            repo, device=device, hf_kwargs={"local_files_only": True}, use_flex_attention=False,
            compile=False, cuda_graphs=False,
        )
        levels = np.asarray(model.quantiles.detach().cpu() if torch.is_tensor(model.quantiles) else model.quantiles, float)

        def run(x, steps):
            item = TimeseriesType(target=torch.from_numpy(x), past_covariates=None, future_covariates=None)
            out = np.asarray(model.forecast([item], prediction_length=steps, output_type="numpy")[0], dtype=np.float32)
            return levels, out.transpose(0, 2, 1)

    else:
        raise ValueError(f"unknown model kind {kind}")
    return run


def forecast(run, closes: np.ndarray, bars: int, steps: tuple[int, ...], short: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Levels and quantiles [markets, horizons, levels]. Horizons up to `short` bars come from one short run,
    longer ones from a separate run, so asking for the day ahead cannot change the two-hour answer."""
    x, active = context(closes, bars)
    near = [k for k in steps if k <= short]
    parts, levels = {}, None
    for length, wanted in ((short, near), (max(steps), [k for k in steps if k > short])):
        if wanted:
            levels, q = run(x, length)
            parts.update({k: q[:, k - 1] for k in wanted})
    out = np.full((closes.shape[1], len(steps), len(levels)), np.nan)
    for h, k in enumerate(steps):
        out[active, h] = np.sort(parts[k], axis=1)
    return levels, out
