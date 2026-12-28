"""Runs one group of lanes in its own process, so a crash or a slow model cannot take the others down."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--round", required=True, type=Path)
    ap.add_argument("--group", required=True)
    ap.add_argument("--threads", required=True, type=int)
    ap.add_argument("--models", required=True, type=Path)
    a = ap.parse_args()
    os.environ.update(
        HF_HOME=str(a.models), HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS=str(a.threads), MKL_NUM_THREADS=str(a.threads),
    )
    import numpy as np

    from . import config, files, regression, rivals

    cfg = config.load(a.config)
    with np.load(a.round / "inputs.npz", allow_pickle=False) as z:
        times, closes, cutoff = z["times"], z["closes"], int(z["cutoff"])
    if len(times) != cfg.history or int(times[-1]) + cfg.bar != cutoff:
        raise SystemExit("inputs do not end at the cut-off")
    lanes = [lane for lane in cfg.lanes if group_of(lane) == a.group]
    common = dict(cutoff=cutoff, markets=cfg.markets, horizons=cfg.horizons)

    if a.group == "regression":
        coef = regression.load(Path(a.config).parent / "regression.json")["lanes"]
        for lane in lanes:
            fc = regression.forecast(
                times, closes, cfg.classes, coef[lane["id"]], cfg.steps, cfg.levels, cfg.draws, seed=cutoff, bar=cfg.bar
            )
            files.write_forecast(a.round / f"{lane['id']}.npz", lane=lane["id"], levels=cfg.levels, **fc, **common)
        return

    import torch

    torch.set_num_threads(a.threads)
    pin = cfg.models[a.group]
    rivals.check_weights(a.models, pin)
    run = rivals.load(pin["kind"], pin["repo"])
    for lane in lanes:
        t0 = time.time()
        levels, q = rivals.forecast(run, closes, lane["context_days"] * 86400 // cfg.bar, cfg.steps)
        notes = {"seconds": round(time.time() - t0, 1), "threads": a.threads, "torch": torch.__version__}
        files.write_forecast(a.round / f"{lane['id']}.npz", lane=lane["id"], levels=levels, quantiles=q, notes=notes, **common)
        print(json.dumps({"lane": lane["id"], **notes}), file=sys.stderr, flush=True)


def group_of(lane: dict) -> str:
    return "regression" if lane["kind"] == "regression" else lane["model"]


if __name__ == "__main__":
    main()
