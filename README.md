# market-world-bench

A live, forward-only forecasting benchmark across 58 continuous perpetual markets (29 crypto, 24 equities and indices, 5 commodities) with a hash-chained ledger, immutable price snapshots, pinned open-weight baselines, and strictly proper marginal and joint scoring. Paired with public forward grading at [cohorra.com/scorecard](https://cohorra.com/scorecard) ([github.com/ZainAlzh](https://github.com/ZainAlzh)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/round-protocol-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/round-protocol-light.png">
  <img alt="market-world-bench anti-leak forward-only even-UTC-hour round timeline, 240 second hard commit gate, and SHA-256 hash-chained ledger" src="assets/round-protocol-dark.png">
</picture>

## Why I built this

Most financial ML benchmarks are backtests. Even careful backtests leak in quiet ways: a revised candle series, a feature normalized over the whole split, a tuned hyperparameter that quietly saw a crash week, or a dead ticker dropped in hindsight. Once a model is scored on past prices, nobody outside the room can tell whether the forecast was actually produced before the move happened.

`market-world-bench` flips the evaluation order. Every two hours (on even UTC hours), the runner snapshots 5-minute last-trade prices up to the exact cut-off, runs each model family in its own isolated CPU subprocess, and requires every forecast file to be hashed and committed to an append-only ledger within 4 minutes of the cut-off, one full minute before the shortest 5-minute horizon closes. A late or crashed lane stays missed; nothing is ever backfilled. Outcomes settle later from prices alone without opening any forecast file.

## Benchmark design

- **Universe (`bench.json`):** 58 round-the-clock perpetual markets on Hyperliquid across three asset classes (`crypto`, `equity`, `commodity`), spanning 7 horizons: 5m, 15m, 30m, 1h, 2h, 4h, and 24h.
- **Baselines (`har-x` and `har-x-clock`):** Log-linear Student-t scale regressions over trailing 1h, 1d, and 1w realized variance plus class-level and panel-level stress, paired with a Student-t copula for joint cross-market draws (`src/mwbench/regression.py`). `har-x-clock` divides out and re-applies a 144-slot New York half-hour seasonality curve (weekday, Saturday, Sunday). Coefficients were fitted once on June 5 to November 17, 2026 public candle history and frozen in `regression.json`.
- **Pinned open-weight rivals:** Adapters for `Chronos-3` (Base and Small), `Timestral-209M`, and `TiRex-2` (each run with 1-day and 7-day contexts), verified file-by-file against exact Hugging Face commit revisions and SHA-256 digests (`weights_sha256` and `config_sha256`) in `bench.json` before a single forward pass runs.
- **Immutable prices (`store.py`):** SQLite WAL bar store where the first observed close for `(market, bar_open)` is final. Later discrepancies are written to a separate `revisions` table instead of overwriting history. A feed hole (>50% of markets silent on the boundary bar) refuses the round or voids the affected outcome so stale prices never look like real moves.
- **Tamper-evident ledger (`files.py`):** Append-only `ledger.jsonl` locked with `flock`, where every line hashes the prior line plus the SHA-256 of the rules file, input price panel, model weights, and posted `.npz` forecast. Crash-truncated lines are quarantined into `.torn-*` files and logged as a `repaired` event. Pairing the ledger with an off-host mirror (`copy` in `site.json`) catches trailing truncation too.
- **Proper scoring (`score.py`):** Continuous Ranked Probability Score (CRPS) on 256 evenly spaced quantile draws interpolated on a Student-t(5) scale (so a model emitting 7 quantiles is not penalized against one emitting 27), paired with cross-market variogram scoring for joint co-movement and block-averaged paired t-tests to handle overlapping 24h windows. Scoring is locked behind `season_start` in `bench.json` so shakedown rounds cannot be cherry-picked.

## Layout

- `bench.json`: Frozen rules, 58 markets, 7 horizons, 10 lanes, and pinned rival SHA-256 digests.
- `regression.json`: Pre-fitted `har-x` and `har-x-clock` parameters (baseline fit data: Hydromancer Reservoir, CC BY 4.0).
- `src/mwbench/feeds.py`: Zero-dependency `HyperliquidFeed` (pulls closed 5m candles from `https://api.hyperliquid.xyz/info` `candleSnapshot`) and deterministic `SyntheticFeed` for offline smoke runs.
- `src/mwbench/rounds.py`: Strict clock-gated round runner, subprocess isolation, guest lane collection, settlement, and blind coverage accounting.
- `src/mwbench/score.py`: CRPS, variogram joint scoring, rank-linked copula evaluation, and day-block paired inference.
- `src/mwbench/cli.py`: `mwbench` CLI (`round`, `status`, `verify`).
- `requirements.lock`: Exact frozen package versions used for the open-weight rival lanes.

## Quickstart

Requires Python 3.11+ on Linux or macOS (`ledger.jsonl` uses POSIX `fcntl.flock`). Core installation needs only `numpy` and `scipy`:

```sh
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Run the test suite (covers bar immutability, leak-free features, CRPS/variogram accuracy, ledger tamper detection, feed chunking/retries, and real worker subprocess execution):

```sh
pytest -q
```

Copy `site.example.json` to `site.json` to configure paths and thread counts for a live machine:

```sh
cp site.example.json site.json
mwbench --site site.json status
mwbench --site site.json verify
```

To run live scheduled rounds via `systemd` timer or `cron`, trigger `mwbench --site site.json round` at `:00` of every even UTC hour (`00:00`, `02:00`, ..., `22:00` UTC). To test an offline round immediately without waiting for the UTC clock, invoke `mwbench.rounds.run` directly with `SyntheticFeed` and a test clock (see `tests/test_cli_and_feeds.py`).

To enable the 8 open-weight rival lanes in addition to the two regression baselines, install the frozen ML environment from `requirements.lock` (using `--extra-index-url https://download.pytorch.org/whl/cpu` for the CPU `torch` wheel) and prefetch the pinned Hugging Face revisions from `bench.json` into the configured `models` directory (`HF_HUB_OFFLINE=1` is enforced inside every worker subprocess).

## Scope notes

- `season_start` in `bench.json` is `null` by default (shakedown mode). `score.require_season` refuses to score rounds prior to an explicitly pre-registered UTC start timestamp.
- Models with non-commercial licenses (such as TimesFM-3) are intentionally excluded from `bench.json`.
- `mwbench.files.Ledger` uses POSIX `fcntl.flock` and targets Linux and macOS runners.

## License & data attribution

Code is licensed under the [MIT License](LICENSE).

Baseline regression parameters in `regression.json` were fitted on public one-minute candle history from [Hydromancer Reservoir](https://hydromancer.xyz), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (see [NOTICE](NOTICE)).

## Deep dive

Read the full write-up on the 240-second hard commit gate, `flock` hash-chained ledger, Student-t(5) quantile-space CRPS, and the 23.1x NY session variance swing at [zainalzh.github.io/writing/forward-only-market-eval.html](https://zainalzh.github.io/writing/forward-only-market-eval.html).
