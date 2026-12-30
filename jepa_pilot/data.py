"""Play real Boxing: the training data, the average-position baseline and the R20 evaluation sequences.

  python -m jepa_pilot.data collect --workers 8    $WORK/data/boxing.h5 and results/dataset.json
  python -m jepa_pilot.data starts  --workers 8    $WORK/data/baseline.npz
  python -m jepa_pilot.data r20     --workers 8    $WORK/rollouts/R20/real

Each episode is one task for one single-threaded worker process and is saved on its own, so a killed job continues where it stopped.
Which episodes are used depends only on their seeds, never on the number of workers or on the order in which they finish.
"""
from __future__ import annotations

import argparse
import multiprocessing
import os
import shutil
import signal
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from . import constants as C
from . import io, paths

SAVED_RUN_AGAIN = 85     # exit code, see docs/interfaces.md
FULL_EPISODE = 1784      # agent steps in a two-minute match; knock-outs are shorter. Only used to plan work and estimate time.


# ------------------------------------------------------------------------------------------------ worker processes
def available_cpus() -> int:
    """CPUs Slurm gave us, not all those of the node."""
    return len(os.sched_getaffinity(0))


def exit_85_on_signal() -> None:
    """Slurm warns a job before killing it. Finished episodes are already on disk, so just leave."""
    def stop(sig, _frame):
        for s in (signal.SIGUSR1, signal.SIGTERM):
            signal.signal(s, signal.SIG_IGN)
        print(f"got {signal.Signals(sig).name}: finished items are saved, run the same command again", flush=True)
        raise SystemExit(SAVED_RUN_AGAIN)
    for s in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(s, stop)


def _init_worker() -> None:
    for s in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):   # the parent decides; it kills its workers itself
        signal.signal(s, signal.SIG_IGN)
    import cv2
    cv2.setNumThreads(1)


@contextmanager
def worker_pool(workers: int):
    """Spawned processes with one thread each. Unlike multiprocessing.Pool, a worker killed for lack of memory raises an error here."""
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "SF_TORCH_THREADS"):
        os.environ[k] = "1"                           # inherited by the workers before they import numpy or torch
    os.environ.setdefault("HF_HUB_OFFLINE", "1")      # setup_farmshare.sh already downloaded the weights
    ex = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=_init_worker)
    try:
        yield ex
    except BaseException:
        for p in list((ex._processes or {}).values()):
            p.kill()
        raise
    finally:
        ex.shutdown(cancel_futures=True)


def clock(seconds: float) -> str:
    return f"{int(seconds) // 3600}:{int(seconds) // 60 % 60:02d}:{int(seconds) % 60:02d}"


# ------------------------------------------------------------------------------------------------ playing
def agent_policy(seed: int) -> Callable:
    """DIAMOND's actor-critic with epsilon-greedy noise. Same operations in the same order as Project 1's diamond_io.collect_one, so a
    seed gives the same episode (tests/test_data.py checks this)."""
    import torch
    from spectral_forensics import diamond_io
    ac = diamond_io.load_diamond(C.GAME, "cpu")[0].actor_critic
    rng, gen = np.random.default_rng(seed), torch.Generator().manual_seed(seed)
    state = [torch.zeros(1, ac.lstm_dim), torch.zeros(1, ac.lstm_dim)]

    @torch.no_grad()
    def choose(t: int, obs: np.ndarray) -> int:
        logits, _, state[:] = ac.predict_act_value(diamond_io._to_model(obs[None], "cpu"), tuple(state))
        a = int(torch.multinomial(torch.softmax(logits.float(), -1), 1, generator=gen).item())
        return int(rng.integers(C.N_ACTIONS)) if rng.random() < C.EPSILON else a
    return choose


def random_policy(seed: int) -> Callable:
    """Uniform random actions, each held for 1 / HOLD_P steps on average."""
    rng, last = np.random.default_rng(seed), [0]

    def choose(t: int, obs: np.ndarray) -> int:
        if t == 0 or rng.random() < C.HOLD_P:
            last[0] = int(rng.integers(C.N_ACTIONS))
        return last[0]
    return choose


MAKE_POLICY = {C.AGENT: agent_policy, C.RANDOM: random_policy}   # a new policy, with its own random state, for every episode


@dataclass
class Episode:
    frames: np.ndarray    # uint8 [T,64,64,3]
    actions: np.ndarray   # int64 [T]; actions[t] is chosen after seeing frames[t]
    ram: np.ndarray       # uint8 [T,128], read when frames[t] was made
    ret: float            # game score: points landed minus points taken
    ended: bool           # the match finished (False: stopped after T steps)


def play(seed: int, choose: Callable, T: int | None = None) -> Episode:
    """One episode from an environment seed, to its end or to T frames. choose(t, frame) returns the action."""
    from spectral_forensics.diamond_io import make_env
    env = make_env(C.GAME)
    assert env.action_space.n == C.N_ACTIONS
    frames, actions, ram, ret, ended = [], [], [], 0.0, False
    try:
        obs, _ = env.reset(seed=seed)
        while True:
            frames.append(obs), ram.append(np.array(env.unwrapped.ale.getRAM(), np.uint8))
            actions.append(int(choose(len(actions), obs)))
            if len(frames) == T:
                break
            obs, reward, terminated, truncated, _ = env.step(actions[-1])
            ret += float(reward)
            if terminated or truncated:   # the wrapper returns a stale picture here, so the final observation is not kept
                ended = True
                break
    finally:
        env.close()
    return Episode(np.stack(frames), np.array(actions, np.int64), np.stack(ram), ret, ended)


def make_labels(ram: np.ndarray, tracked: np.ndarray) -> np.ndarray:
    """RAM [T,128] and tracker positions [T,object,xy] -> [T, len(LABELS)]."""
    decimal = lambda byte: 10 * (byte >> 4) + (byte & 15)     # the game stores these as two decimal digits, so 0x59 means 59
    col = lambda name: ram[:, C.RAM[name]].astype(np.float32)
    cols = [slope * col(n) + offset for n, (slope, offset) in C.RAM_TO_PX.items()]
    cols += [60.0 * (ram[:, C.RAM_MINUTE] >> 4) + decimal(ram[:, C.RAM["clock"]])]
    cols += [decimal(ram[:, C.RAM[n]]) for n in ("player_score", "opponent_score")]
    return np.concatenate([np.stack(cols, 1), tracked.reshape(-1, 4)], 1).astype(np.float32)   # (object, xy) is the order of LABELS


# ------------------------------------------------------------------------------------------------ scheduling
@dataclass
class Stream:
    """Episodes wanted from one seed range: the shortest run of consecutive seeds whose values add up to `target`."""
    name: str
    task: Callable         # task(*args, seed) -> value, run in a worker
    args: tuple
    seeds: range
    target: int
    guess: float           # value of a typical episode, used until some have finished
    steps: int             # agent steps of a typical episode, for the time estimate
    done: dict[int, float] = field(default_factory=dict)
    launched: int = 0

    def wants_more(self) -> bool:
        have, running = sum(self.done.values()), self.launched - len(self.done)
        return have + running * (have / len(self.done) if self.done else self.guess) < self.target

    def chosen(self) -> list[int]:
        total, out = 0.0, []
        for seed in self.seeds:
            if total >= self.target:
                return out
            total += self.done[seed]
            out.append(seed)
        return out


def gather(streams: list[Stream], workers: int, what: str) -> list[list[int]]:
    """Run episodes until every stream has enough. Returns the seeds each stream uses, in order (a few extra episodes may be played)."""
    start, last, running = time.time(), 0.0, {}
    expected = sum(s.steps * s.target / s.guess for s in streams)
    with worker_pool(workers) as ex:
        while True:
            for s in streams:
                while len(running) < workers and s.wants_more():
                    if s.launched == len(s.seeds):
                        raise RuntimeError(f"{what}: {s.name} used all {len(s.seeds)} seeds and is still short of {s.target}")
                    seed = s.seeds[s.launched]
                    running[ex.submit(s.task, *s.args, seed)] = s, seed
                    s.launched += 1
            if not running:
                return [s.chosen() for s in streams]
            for f in wait(running, return_when=FIRST_COMPLETED).done:
                s, seed = running.pop(f)
                s.done[seed] = f.result()
            now = time.time() - start
            if now - last > 10 or not running:
                last = now
                share = sum(s.steps * min(sum(s.done.values()), s.target) / s.guess for s in streams) / expected
                print(f"{what} {clock(now)}  " + ", ".join(f"{s.name} {sum(s.done.values()):.0f}/{s.target}" for s in streams)
                      + (f"  ETA {clock(now * (1 / share - 1))}" if share else ""), flush=True)


def policy_seeds(name: str, policy: int) -> range:
    """The agent takes the first half of a seed range and random play the second, so they never share a start."""
    r = C.SEEDS[name]
    half = len(r) // 2
    return r[half * policy:half * (policy + 1)]


# ------------------------------------------------------------------------------------------------ collect
def shard_path(policy: int, seed: int) -> Path:
    return paths.dataset().parent / "episodes" / f"{C.POLICIES[policy]}_{seed}.npz"


def collect_episode(count_steps: bool, policy: int, seed: int) -> int:
    """Play and label one whole match unless it is already saved. Returns its length, or 1 when episodes are counted."""
    path = shard_path(policy, seed)
    if not path.exists():
        e = play(seed, MAKE_POLICY[policy](seed))
        with io.atomic(path) as tmp:
            np.savez_compressed(tmp, frames=e.frames, actions=e.actions, ram=e.ram, labels=make_labels(e.ram, io.track_positions(e.frames)),
                                ret=e.ret)
    with np.load(path) as z:
        return len(z["actions"]) if count_steps else 1


def collect(workers: int, agent_steps: int, random_steps: int, val_episodes: int, force: bool) -> None:
    out, summary = paths.dataset(), paths.results() / "dataset.json"
    budget = {C.AGENT: agent_steps, C.RANDOM: random_steps}
    if out.exists() and summary.exists() and not force:
        import h5py
        with h5py.File(out, "r") as f:
            n, split, pol = f["ep_len"][:], f["ep_split"][:], f["ep_policy"][:]
        for p in budget:
            got = int(n[(split == C.TRAIN) & (pol == p)].sum()), int(((split == C.VAL) & (pol == p)).sum())
            if got != (budget[p], val_episodes):
                raise SystemExit(f"{out} holds {got[0]} training steps and {got[1]} validation episodes of the {C.POLICIES[p]} policy, not "
                                 f"{budget[p]} and {val_episodes}. Use --force to replace it.")
        return print(f"skip: {out} exists")
    shards = shard_path(0, 0).parent
    if force:
        shutil.rmtree(shards, ignore_errors=True)

    streams, kind = [], []
    for p in budget:      # agent episodes first: they are slower
        name, n = C.POLICIES[p], FULL_EPISODE
        streams.append(Stream(f"{name} train steps", collect_episode, (True, p), policy_seeds("train", p), budget[p], n, n))
        streams.append(Stream(f"{name} val episodes", collect_episode, (False, p), policy_seeds("val", p), val_episodes, 1, n))
        kind += [(C.TRAIN, p), (C.VAL, p)]
    chosen = gather(streams, workers, "collect")

    # Fixed order: training then validation, agent then random, by seed. The last training episode of each policy is cut to hit the budget.
    todo = sorted((split, p, seed) for (split, p), seeds in zip(kind, chosen) for seed in seeds)
    lengths, left = [], dict(budget)
    for split, p, seed in todo:
        with np.load(shard_path(p, seed)) as z:
            n = len(z["actions"])
        if split == C.TRAIN:
            n = min(n, left[p])
            left[p] -= n
        lengths.append(n)
    assert not any(left.values()), left
    N, offset = sum(lengths), np.concatenate([[0], np.cumsum(lengths)])
    data = dict(frames=np.empty((N, C.SIZE, C.SIZE, 3), np.uint8), actions=np.empty(N, np.int64), ram=np.empty((N, 128), np.uint8),
                labels=np.empty((N, len(C.LABELS)), np.float32))
    returns = []
    for (_, p, seed), a, b in zip(todo, offset, offset[1:]):
        with np.load(shard_path(p, seed)) as z:
            for k, v in data.items():
                v[a:b] = z[k][:b - a]
            returns.append(float(z["ret"]))
    split, pol, seeds = np.array(todo).T
    io.write_json(summary, summarise(data["labels"], np.array(lengths), split, pol, seeds, np.array(returns)))
    io.write_dataset(out, data["frames"], data["actions"], data["ram"], data["labels"], lengths, split, pol, seeds)
    shutil.rmtree(shards)
    print(f"wrote {out}: {N} steps, {len(todo)} episodes", flush=True)


def summarise(labels, lengths, split, pol, seeds, returns) -> dict:
    """What is in the dataset, and how well the two position sources agree."""
    out = {"steps": int(lengths.sum()), "episodes": len(lengths), "policies": {}}
    row_pol = np.repeat(pol, lengths)
    for p, name in enumerate(C.POLICIES):
        x = labels[row_pol == p]
        ram, trk = x[:, :4].reshape(-1, 2, 2), x[:, C.TRK_COLUMNS].reshape(-1, 2, 2)
        err = np.linalg.norm(ram - trk, axis=-1)
        d = {}
        for s, sname in ((C.TRAIN, "train"), (C.VAL, "val")):
            e = (pol == p) & (split == s)
            d[sname] = {"episodes": int(e.sum()), "steps": int(lengths[e].sum()), "seeds": seeds[e].tolist(), "lengths": lengths[e].tolist(),
                        "full_episode_returns": returns[e].tolist(), "mean_return": float(returns[e].mean()) if e.any() else None}
        d["player_std_px_xy"] = np.nanstd(trk[:, 0], 0).tolist()
        d["tracker_miss_rate"] = {o: float(np.isnan(err[:, i]).mean()) for i, o in enumerate(C.OBJECTS)}
        d["ram_vs_tracker_px"] = {o: dict(zip(("median", "p95"), np.nanpercentile(err[:, i], (50, 95)).tolist()))
                                  for i, o in enumerate(C.OBJECTS)}
        out["policies"][name] = d
    return out


# ------------------------------------------------------------------------------------------------ starts
def start_path(policy: int, T: int, seed: int) -> Path:
    return paths.baseline().parent / "starts" / f"{C.POLICIES[policy]}_{seed}_T{T}.npz"


def start_episode(policy: int, T: int, seed: int) -> int:
    """First T steps of a match. Returns 0 if it ended earlier: like P20 and R20, the baseline only uses matches that last T steps."""
    path = start_path(policy, T, seed)
    if not path.exists():
        e = play(seed, MAKE_POLICY[policy](seed), T)
        with io.atomic(path) as tmp:
            np.savez(tmp, ended=e.ended, positions=io.track_positions(e.frames), frame_sum=e.frames.sum(0, dtype=np.int64))
    with np.load(path) as z:
        return int(not z["ended"])


def starts(workers: int, n_starts: int, T: int, force: bool) -> None:
    out = paths.baseline()
    if out.exists() and not force:
        with np.load(out) as z:
            if z["starts_pos"].shape[1:3] != (n_starts, T):
                raise SystemExit(f"{out} holds {z['starts_pos'].shape[1:3]} (starts, steps), not {(n_starts, T)}. Use --force to replace it.")
        return print(f"skip: {out} exists")
    shards = start_path(0, T, 0).parent
    if force:
        shutil.rmtree(shards, ignore_errors=True)
    chosen = gather([Stream(name, start_episode, (p, T), policy_seeds("starts", p), n_starts, 1, T) for p, name in enumerate(C.POLICIES)],
                    workers, "starts")
    pos, total, used = [], [], []
    for p, seeds in enumerate(chosen):
        z = [dict(np.load(start_path(p, T, s))) for s in seeds]
        z = [(s, d) for s, d in zip(seeds, z) if not d["ended"]]
        pos.append([d["positions"] for _, d in z]), total.append(sum(d["frame_sum"] for _, d in z)), used.append([s for s, _ in z])
        print(f"starts: {C.POLICIES[p]} used {len(z)} episodes, skipped {len(seeds) - len(z)} that ended before step {T}")
    pos = np.array(pos, np.float32)
    never = np.isnan(pos).all(1)
    if never.any():
        raise RuntimeError(f"no start has a tracked position at (policy, step, object) {np.argwhere(never.any(-1))[:5].tolist()}: use more starts")
    with io.atomic(out) as tmp:
        np.savez_compressed(tmp, starts_pos=pos, mean_pos=np.nanmean(pos, 1), seeds=np.array(used),
                            mean_frame=(np.array(total) / (n_starts * T)).round().astype(np.uint8))
    shutil.rmtree(shards)
    print(f"wrote {out}", flush=True)


# ------------------------------------------------------------------------------------------------ R20
def r20_episode(T: int, seed: int) -> int:
    path = paths.rollout_file("R20", "real", "real", seed)
    if not path.exists():
        policy = C.SET_POLICY["R20"]
        e = play(seed, MAKE_POLICY[policy](seed), T)
        if e.ended:
            raise RuntimeError(f"R20 seed {seed}: the match ended after {len(e.actions)} steps, before {T}")
        io.save_rollout("R20", io.Rollout(seed, "real", "real", e.actions, io.track_positions(e.frames), frames=e.frames, policy=policy))
    elif (n := len(io.load_rollout(path).actions)) != T:
        raise RuntimeError(f"{path} has {n} steps, not {T}. Use --force to replace it.")
    return 1


def r20(workers: int, n: int, T: int, force: bool) -> None:
    seeds = C.SEEDS["R20"][:n]
    if force:
        for s in seeds:
            paths.rollout_file("R20", "real", "real", s).unlink(missing_ok=True)
    gather([Stream("sequences", r20_episode, (T,), seeds, n, 1, T)], workers, "r20")
    pos = np.stack([io.load_rollout(paths.rollout_file("R20", "real", "real", s)).positions for s in seeds])
    std, miss = np.nanstd(pos[:, :, 0], (0, 1)).round(2), np.isnan(pos[..., 0]).mean((0, 1)).round(4)
    print(f"R20: {n} sequences of {T} steps in {paths.rollout_dir('R20', 'real', 'real')}\n"
          f"     player std (x, y) {std} px, tracker misses (player, opponent) {miss}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = {c: sub.add_parser(c) for c in ("collect", "starts", "r20")}
    for q in p.values():
        q.add_argument("--workers", type=int, default=available_cpus())
        q.add_argument("--force", action="store_true", help="start again and replace existing outputs (not for jobs that requeue)")
    p["collect"].add_argument("--agent-steps", type=int, default=75000)
    p["collect"].add_argument("--random-steps", type=int, default=25000)
    p["collect"].add_argument("--val-episodes", type=int, default=10, help="whole validation episodes per policy")
    p["starts"].add_argument("--n-starts", type=int, default=200, help="per policy")
    p["r20"].add_argument("--n", type=int, default=len(C.SEEDS["R20"]))
    for c in ("starts", "r20"):
        p[c].add_argument("--T", type=int, default=C.T_EVAL)
    args = vars(ap.parse_args())
    exit_85_on_signal()
    {"collect": collect, "starts": starts, "r20": r20}[args.pop("cmd")](**args)


if __name__ == "__main__":
    main()
