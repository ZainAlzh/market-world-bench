"""One round: take prices up to the cut-off, run every lane, post each forecast before the deadline, settle old rounds.

A round that is missed stays missed. Nothing here can create a forecast after its deadline.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import files
from .config import Config, stamp
from .store import BarStore, carry, panel_sha256
from .worker import group_of

MARGIN = 5  # seconds before the deadline at which we stop posting
SOURCE = Path(__file__).resolve().parents[1]  # fixed at import, so a new release cannot change a round under way


class RoundRefused(RuntimeError):
    pass


def latest_cutoff(cfg: Config, now: float) -> int:
    return int(now) // cfg.round_every * cfg.round_every


def run(cfg: Config, site: dict, feed, cutoff: int, clock=time.time, guests=()) -> dict:
    state = Path(site["state"])
    deadline = cutoff + cfg.deadline
    if cutoff % cfg.round_every:
        raise RoundRefused("cut-off is not on the schedule")
    if not cutoff <= clock() < deadline - MARGIN:
        raise RoundRefused(f"{stamp(cutoff)} is not open; a missed round is never filled in later")
    folder = state / "rounds" / stamp(cutoff)
    try:
        folder.mkdir(parents=True)
    except FileExistsError:
        raise RoundRefused(f"{stamp(cutoff)} was already started") from None

    store: BarStore | None = None
    workers: dict = {}
    opened = False
    try:
        store, ledger = BarStore(state / "bars.sqlite3", cfg.bar), files.Ledger(state / "ledger.jsonl", clock)
        feed.update(store, cfg.markets, cutoff, give_up_at=deadline - 150)
        times, closes = store.closes(cfg.markets, cutoff, cfg.history)
        if feed_hole(closes):
            raise RoundRefused("fewer than half the markets traded in the last bar, so the price feed has a hole")
        inputs = panel_sha256(times, closes)
        needed = carry(closes)[1][-1] < cfg.stale // cfg.bar  # traded recently enough to count in the outcome
        np.savez(folder / "inputs.npz", times=times, closes=closes, cutoff=cutoff)
        ledger.append(event="opened", round=stamp(cutoff), cutoff=cutoff, deadline=deadline, inputs=inputs, rules=cfg.sha256, code=site.get("code", "unknown"), markets=int(needed.sum()))
        opened = True

        workers = start_workers(cfg, site, folder)
        waiting, failed = {lane["id"]: lane for lane in cfg.lanes}, {}
        visiting = {g.id: g for g in guests}  # forecasts made elsewhere; same deadline, but they never count toward coverage
        while (waiting or visiting) and clock() < deadline - MARGIN:
            done = {g: p.poll() for g, p in workers.items()}
            for lane in list(waiting.values()):
                path = folder / f"{lane['id']}.npz"
                if path.exists():
                    try:
                        fc = files.read_forecast(path)
                        files.check_forecast(fc, lane=lane, cutoff=cutoff, markets=cfg.markets, horizons=cfg.horizons, needed=needed)
                    except Exception as e:
                        failed[lane["id"]] = f"rejected: {e}"
                    else:
                        post(ledger, cfg, lane, path, cutoff, inputs, clock, deadline, failed)
                    del waiting[lane["id"]]
                elif done[group_of(lane)] is not None:
                    failed[lane["id"]] = f"worker exited with {done[group_of(lane)]}"
                    del waiting[lane["id"]]
            for g in list(visiting.values()):
                if welcome(g, folder, cfg, ledger, cutoff, inputs, needed, clock, deadline):
                    del visiting[g.id]
            time.sleep(0.2)
        for p in workers.values():
            if p.poll() is None:
                p.kill()
                if hasattr(p, "wait"):
                    p.wait()
        workers.clear()
        failed.update({k: "not ready by the deadline" for k in waiting})
        for lane_id, why in failed.items():
            ledger.append(event="missed", round=stamp(cutoff), lane=lane_id, why=why)
        (folder / "inputs.npz").unlink()  # the store reproduces it, and its fingerprint is in the ledger
        settled = settle(cfg, state, store)
        return {"round": stamp(cutoff), "posted": len(cfg.lanes) - len(failed), "failed": failed, "settled": settled}
    except BaseException:
        if not opened:
            inputs_path = folder / "inputs.npz"
            if inputs_path.exists():
                inputs_path.unlink()
            try:
                folder.rmdir()
            except OSError:
                pass
        raise
    finally:
        for p in workers.values():
            if p.poll() is None:
                p.kill()
                if hasattr(p, "wait"):
                    p.wait()
        if store is not None:
            store.close()


def welcome(guest, folder, cfg, ledger, cutoff, inputs, needed, clock, deadline) -> bool:
    """Post a guest's forecast if it is ready. True when there is nothing more to wait for."""
    path, why = folder / f"{guest.id}.npz", {}
    lane = {"id": guest.id, "kind": "guest"}
    try:
        if guest.collect(path, cutoff, cfg):
            files.check_forecast(files.read_forecast(path), lane=lane, cutoff=cutoff, markets=cfg.markets, horizons=cfg.horizons, needed=needed)
            post(ledger, cfg, lane, path, cutoff, inputs, clock, deadline, why, weights=guest.weights)
        elif clock() < cutoff + guest.wait_seconds:
            return False
        else:
            why[guest.id] = "nothing published for this cut-off in time"
    except Exception as e:
        why[guest.id] = f"{type(e).__name__}: {e}"
    if why:
        ledger.append(event="missed", round=stamp(cutoff), lane=guest.id, why=why[guest.id])
    return True


def post(ledger, cfg, lane, path, cutoff, inputs, clock, deadline, failed, weights=None) -> None:
    digest = files.file_sha256(path)
    if clock() >= deadline - MARGIN:
        failed[lane["id"]] = "finished too late to post"
        return
    guest = {"guest": True} if lane["kind"] == "guest" else {}  # a guest did not see our inputs
    ledger.append(
        event="posted", round=stamp(cutoff), lane=lane["id"], forecast=digest, inputs=None if guest else inputs, rules=cfg.sha256,
        weights=weights or cfg.models.get(lane.get("model"), {}).get("weights_sha256"), **guest,
    )
    if clock() >= deadline:  # the write itself stalled; the line's own time shows it, and it will not count
        failed[lane["id"]] = "the ledger write finished after the deadline"


def start_workers(cfg: Config, site: dict, folder: Path) -> dict:
    env = {**os.environ, "PYTHONPATH": str(SOURCE), "PYTHONDONTWRITEBYTECODE": "1"}
    out = {}
    for group in dict.fromkeys(group_of(lane) for lane in cfg.lanes):
        n = site.get("threads", {}).get(group, 1)
        env_g = {**env, "OMP_NUM_THREADS": str(n), "OPENBLAS_NUM_THREADS": str(n), "MKL_NUM_THREADS": str(n)}
        with open(folder / f"{group}.log", "wb") as log:
            out[group] = subprocess.Popen(
                [sys.executable, "-m", "mwbench.worker", "--config", site["rules"], "--round", str(folder),
                 "--group", group, "--threads", str(n), "--models", site["models"]],
                env=env_g, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            )
    return out


def settle(cfg: Config, state: Path, store: BarStore) -> int:
    """Write down what happened for every finished horizon. Prices only: no forecast is opened here."""
    rounds_dir = state / "rounds"
    if not rounds_dir.exists():
        return 0
    through, n = store.through(), 0
    for folder in sorted(rounds_dir.iterdir()):
        if not folder.is_dir():
            continue
        path = folder / "outcome.json"
        have = read_outcome(path)
        cutoff = parse_stamp(folder.name)
        due = [h for h in cfg.horizons if str(h) not in have and cutoff + h <= through]
        if not due:
            continue
        for h in due:
            have[str(h)] = outcome(cfg, store, cutoff, h)
        tmp = path.with_suffix(".part")
        with open(tmp, "w") as f:
            f.write(json.dumps(have))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        n += len(due)
    return n


def read_outcome(path: Path) -> dict:
    """What has been written down so far. A file cut short by a crash counts as nothing and is written again."""
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, ValueError):
        return {}


def feed_hole(closes: np.ndarray) -> bool:
    """True when most markets are silent in the last bar. In normal times over 99% of them trade in every bar."""
    return bool(np.isfinite(closes[-1]).mean() < 0.5)


def outcome(cfg: Config, store: BarStore, cutoff: int, horizon: int) -> dict:
    """Log price change from the last trade before the cut-off to the last trade before the horizon.
    A market counts only if it traded within `stale` seconds of both times. If the feed has a hole at either
    time, nothing counts: an old price there would look like a real one."""
    back = cfg.stale // cfg.bar
    price, hole = [], False
    for t in (cutoff, cutoff + horizon):
        closes = store.closes(cfg.markets, t, back)[1]
        filled, age = carry(closes)
        price.append(np.where(age[-1] < back, filled[-1], np.nan))
        hole |= feed_hole(closes)
    move = np.log(price[1]) - np.log(price[0])
    ok = np.isfinite(move) & (not hole)
    return {"move": [round(float(v), 10) if k else None for v, k in zip(move, ok)], "counted": int(ok.sum()), "hole": hole}


def parse_stamp(name: str) -> int:
    from datetime import datetime, timezone

    return int(datetime.strptime(name, "%Y-%m-%dT%H%MZ").replace(tzinfo=timezone.utc).timestamp())


def coverage(cfg: Config, state: Path, now: float, since: int | None = None) -> dict:
    """How many scheduled rounds were posted in full and on time. This never looks at how good a forecast was."""
    entries = files.Ledger(state / "ledger.jsonl").verify()
    posted: dict[str, dict[str, float]] = {}
    settled_lanes: dict[str, set] = {}
    failed, markets = set(), {}
    for e in entries:
        name = e.get("round")
        if e.get("lane", cfg.lane_ids[0]) not in cfg.lane_ids:
            continue  # guests are recorded but never counted
        if e["event"] == "posted":
            settled_lanes.setdefault(name, set()).add(e["lane"])
            if e["at"] < parse_stamp(name) + cfg.deadline:
                posted.setdefault(name, {})[e["lane"]] = e["at"] - parse_stamp(name)
        elif e["event"] == "missed":
            settled_lanes.setdefault(name, set()).add(e["lane"])
        elif e["event"] == "opened":
            markets[name] = e["markets"]
        elif e["event"] == "failed":
            failed.add(name)
    first = since if since is not None else min((parse_stamp(e["round"]) for e in entries if "round" in e), default=None)
    if first is None:
        return {"rounds": 0}
    names = [stamp(t) for t in range(first, latest_cutoff(cfg, now - cfg.deadline) + 1, cfg.round_every)]
    current = stamp(latest_cutoff(cfg, now))  # count the round under way as soon as its result is known
    if current not in names and (current in failed or len(settled_lanes.get(current, ())) == len(cfg.lanes)):
        names.append(current)
    full = [len(posted.get(n, {})) == len(cfg.lanes) for n in names]
    due, written, holes = outcomes_due(cfg, state, now)
    return {
        "since": stamp(first), "rounds": len(names), "complete": sum(full),
        "share": round(sum(full) / len(names), 4) if names else None,
        "missed_in_a_row": next((i for i, f in enumerate(reversed(full)) if f), len(full)),
        "lanes": {k: sum(k in posted.get(n, {}) for n in names) for k in cfg.lane_ids},
        "slowest_post_seconds": round(max((max(posted[n].values()) for n in names if posted.get(n)), default=0), 1),
        "fewest_live_markets": min((markets[n] for n in names if n in markets), default=None),
        "outcomes": {"due": due, "written": written, "lost_to_feed_holes": holes},
        "incomplete": [n for n, f in zip(names, full) if not f][-10:],
    }


def outcomes_due(cfg: Config, state: Path, now: float) -> tuple[int, int, int]:
    """Horizons that ended at least one round ago, how many are written down, and how many had no usable prices."""
    rounds_dir = state / "rounds"
    if not rounds_dir.exists():
        return 0, 0, 0
    due = written = holes = 0
    for folder in rounds_dir.iterdir():
        if not folder.is_dir():
            continue
        have = read_outcome(folder / "outcome.json")
        for h in cfg.horizons:
            if parse_stamp(folder.name) + h + cfg.round_every + cfg.deadline <= now:
                due += 1
                written += str(h) in have
                holes += have.get(str(h), {}).get("hole", False)
    return due, written, holes
