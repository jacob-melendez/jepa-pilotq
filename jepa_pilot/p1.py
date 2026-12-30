"""Recover Project 1's 20 paired Boxing rollouts (the P20 set) from its lossless labelling sheets, and prove that they are the originals.

  python -m jepa_pilot.p1        $WORK/rollouts/P20/{real/real,diamond/orig} and results/p20_check.json

Three independent checks, all of which must pass before anything is written:
  1. metrics recomputed from the frames equal Project 1's committed metrics,
  2. tracked positions equal its committed object tracks,
  3. replaying the stored actions in the emulator gives the real frames, pixel for pixel. This ties the actions to the frames.
The actions come from results/p20_actions.npz. Never regenerate them by running the agent: other PyTorch versions sample other actions.
"""
from __future__ import annotations

import argparse

import numpy as np

from . import constants as C
from . import io, paths
from .data import available_cpus, exit_85_on_signal, make_labels, play, worker_pool

# The committed tables are rounded: metrics to 6 significant digits, positions to 3 decimals.
METRIC_RTOL, METRIC_ATOL, TRACK_TOL = 1e-5, 1e-9, 6e-4
COLS, TILE_W = 20, 2 * C.SIZE + 4       # tiles per row; a tile is real | 4 px gap | generated


def read_sheet(path) -> tuple[np.ndarray, np.ndarray]:
    """One sheet -> (real, generated), uint8 [500,64,64,3]."""
    from PIL import Image
    S, T = C.SIZE, C.T_EVAL
    a = np.asarray(Image.open(path).convert("RGB"))
    if a.shape != (T // COLS * S, COLS * TILE_W, 3):
        raise ValueError(f"{path}: unexpected sheet size {a.shape}")
    tiles = a.reshape(T // COLS, S, COLS, TILE_W, 3).swapaxes(1, 2).reshape(T, S, TILE_W, 3)
    return tiles[:, :, :S].copy(), tiles[:, :, S + 4:].copy()


def max_difference(got: np.ndarray, want: np.ndarray, scale=1.0) -> float:
    """Largest |got - want| / scale; infinite if a value is missing on one side only."""
    if (np.isnan(got) != np.isnan(want)).any():
        return float("inf")
    return float(np.nanmax(np.abs(got - want) / scale))


def check_sequence(real, gen, pos_real, pos_gen, seq: int, seed: int, actions: np.ndarray, metrics, tracks) -> dict:
    """`metrics` and `tracks` are Project 1's committed tables."""
    from spectral_forensics.metrics import METRIC_COLUMNS, paired_metrics
    r = {"seq": seq, "seed": seed, "context_equal": bool((real[:C.CTX] == gen[:C.CTX]).all())}
    cols = METRIC_COLUMNS[3:]
    got = paired_metrics(real, gen, C.GAME, seq)[cols].to_numpy(float)
    want = metrics[metrics.seq == seq].sort_values("t")[cols].to_numpy(float)
    r["metrics_max_rel_err"] = max_difference(got, want, np.abs(want) + METRIC_ATOL / METRIC_RTOL)
    r["tracks_max_err_px"] = 0.0
    for i, obj in enumerate(C.P1_OBJECTS):
        t = tracks[(tracks.seq == seq) & (tracks.obj == obj)].sort_values("t")
        for pos, name in ((pos_real, "real"), (pos_gen, "gen")):
            want = t[[f"x_{name}", f"y_{name}"]].to_numpy(float)
            r["tracks_max_err_px"] = max(r["tracks_max_err_px"], max_difference(pos[:, i].astype(float), want))
    e = play(seed, lambda t, _: actions[t], len(actions))
    n = min(len(e.frames), len(real))
    wrong = np.flatnonzero((e.frames[:n] != real[:n]).any((1, 2, 3)))
    r["replay_exact"] = len(e.frames) == len(real) and not len(wrong)
    r["replay_first_wrong_frame"] = int(wrong[0]) if len(wrong) else None
    ram = make_labels(e.ram, np.full((len(e.ram), 2, 2), np.nan))[:n, :4].reshape(-1, 2, 2)
    err = np.linalg.norm(ram - pos_real[:n], axis=-1)       # information only: how good the RAM positions are
    r["ram_vs_tracker_median_px"] = dict(zip(C.OBJECTS, np.nanmedian(err, 0).astype(float).round(3).tolist()))
    r["ok"] = bool(r["context_equal"] and r["replay_exact"] and r["metrics_max_rel_err"] <= METRIC_RTOL and r["tracks_max_err_px"] <= TRACK_TOL)
    return r


def recover(seq: int, seed: int, actions: np.ndarray):
    """Worker: read, track and check one sequence. Writes nothing."""
    import pandas as pd
    root = paths.p1_root()
    real, gen = read_sheet(root / "labeling" / "frames" / f"{C.GAME}_seq{seq:02d}.webp")
    pos_real, pos_gen = io.track_positions(real), io.track_positions(gen)
    metrics, tracks = (pd.read_csv(root / "results" / f"{t}_{C.GAME}.csv") for t in ("metrics", "object_tracks"))
    report = check_sequence(real, gen, pos_real, pos_gen, seq, seed, actions, metrics, tracks)
    make = lambda arm, run, frames, pos: io.Rollout(seed, arm, run, actions, pos, frames=frames, policy=C.SET_POLICY["P20"])
    return report, [make("real", "real", real, pos_real), make("diamond", "orig", gen, pos_gen)]


def load_actions() -> tuple[list[int], np.ndarray]:
    """Seeds and actions [20,500], after checking that they are for the sequences Project 1 lists."""
    import pandas as pd
    with np.load(paths.REPO / "results" / "p20_actions.npz") as z:      # an input, so not $JEPA_RESULTS
        seeds, actions = z["seeds"].tolist(), z["actions"].astype(np.int64)
    m = pd.read_csv(paths.p1_root() / "results" / "rollout_manifest.csv")
    m = m[m.game == C.GAME].sort_values("seq")
    if not (seeds == list(C.SEEDS["P20"]) == m.seed.tolist() and m.seq.tolist() == list(range(len(seeds)))):
        raise SystemExit("results/p20_actions.npz, constants.SEEDS and Project 1's rollout_manifest.csv list different sequences")
    if actions.shape != (len(seeds), C.T_EVAL):
        raise SystemExit(f"results/p20_actions.npz has shape {actions.shape}")
    return seeds, actions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=available_cpus())
    ap.add_argument("--force", action="store_true", help="start again and replace existing outputs (not for jobs that requeue)")
    args = ap.parse_args()
    exit_85_on_signal()
    seeds, actions = load_actions()
    out = paths.results() / "p20_check.json"
    files = [paths.rollout_file("P20", arm, run, s) for arm, run in (("real", "real"), ("diamond", "orig")) for s in seeds]
    if out.exists() and all(f.exists() for f in files) and not args.force:
        return print("skip: P20 already recovered")
    reports, rollouts = [], []
    with worker_pool(args.workers) as ex:
        for report, pair in ex.map(recover, range(len(seeds)), seeds, actions):
            print(report, flush=True)
            reports.append(report)
            rollouts += pair
    bad = [r["seq"] for r in reports if not r["ok"]]
    if bad:
        raise SystemExit(f"P20 does NOT match Project 1 for sequences {bad} (details above). Nothing was written.")
    for r in rollouts:
        io.save_rollout("P20", r)
    io.write_json(out, {"passed": len(reports), "of": len(seeds), "sequences": reports,
                        "tolerance": {"metrics_rel": METRIC_RTOL, "metrics_abs": METRIC_ATOL, "tracks_px": TRACK_TOL}})
    print(f"P20 verified: {len(reports)}/{len(seeds)}. Wrote {len(rollouts)} rollouts and {out}", flush=True)


if __name__ == "__main__":
    main()
