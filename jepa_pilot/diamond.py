"""DIAMOND open-loop rollouts r0...r7 on the evaluation sequences.

  python -m jepa_pilot.diamond --set P20 R20 --workers 8        $WORK/rollouts/<set>/diamond/r<run>

One file per rollout, so a killed job continues. Runs are done in order (all of r0 first), so a partial result is still balanced.
A seed gives the same rollout only on the same kind of processor, so don't mix --device cpu and cuda in one set.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import as_completed

import numpy as np

from . import constants as C
from . import io, paths
from .data import available_cpus, clock, exit_85_on_signal, worker_pool


def rollout_seed(seed: int, run: int) -> int:
    """Noise seed: different for every (sequence, run), and never one of Project 1's."""
    return (run + 1) * 100_000 + seed


def generate(set_name: str, seed: int, run: int, T: int, device: str) -> None:
    from spectral_forensics.diamond_io import rollout_world_model
    real = io.load_rollout(paths.rollout_file(set_name, "real", "real", seed))
    if len(real.actions) < T:
        raise ValueError(f"{set_name} seed {seed} has only {len(real.actions)} real steps, not {T}")
    gen = rollout_world_model(C.GAME, real.frames[:T], real.actions[:T], ctx=C.CTX, seed=rollout_seed(seed, run), device=device)
    assert (gen[:C.CTX] == real.frames[:C.CTX]).all()
    io.save_rollout(set_name, io.Rollout(seed, "diamond", f"r{run}", real.actions[:T], io.track_positions(gen), frames=gen, policy=real.policy))


def is_done(set_name: str, seed: int, run: int, T: int) -> bool:
    path = paths.rollout_file(set_name, "diamond", f"r{run}", seed)
    if not path.exists():
        return False
    with np.load(path) as z:
        n = len(z["actions"])
    if n != T:
        raise SystemExit(f"{path} has {n} steps, not {T}. Use --force to replace it.")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", nargs="+", choices=list(C.SET_POLICY), default=list(C.SET_POLICY))
    ap.add_argument("--workers", type=int, default=available_cpus())
    ap.add_argument("--runs", type=int, default=C.N_DIAMOND_RUNS)
    ap.add_argument("--T", type=int, default=C.T_EVAL)
    ap.add_argument("--n-seq", type=int, default=20, help="first sequences of each set")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force", action="store_true", help="start again and replace existing outputs (not for jobs that requeue)")
    args = ap.parse_args()
    exit_85_on_signal()
    every = [(s, seed, run) for run in range(args.runs) for s in args.set for seed in C.SEEDS[s][:args.n_seq]]
    missing = [f"{s}/s{seed}" for s, seed, run in every if run == 0 and not paths.rollout_file(s, "real", "real", seed).exists()]
    if missing:
        raise SystemExit(f"real sequences missing: {missing}. Run jepa_pilot.p1 (P20) and jepa_pilot.data r20 (R20) first.")
    todo = [t for t in every if args.force or not is_done(*t, args.T)]
    print(f"{len(every)} rollouts of {args.T} steps, {len(todo)} to do, {args.workers} workers on {args.device}", flush=True)
    if not todo:
        return
    start = time.time()
    with worker_pool(min(args.workers, len(todo))) as ex:
        jobs = {ex.submit(generate, *t, args.T, args.device): t for t in todo}
        for k, f in enumerate(as_completed(jobs), 1):
            f.result()
            s, seed, run = jobs[f]
            now = time.time() - start
            print(f"{k}/{len(todo)} {s}/r{run}/s{seed}  {clock(now)}  ETA {clock(now / k * (len(todo) - k))}", flush=True)
    print("all rollouts done", flush=True)


if __name__ == "__main__":
    main()
