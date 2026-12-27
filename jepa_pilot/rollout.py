"""All rollouts of one trained JEPA, and the "same ruler" versions of DIAMOND and the baselines. Arms: docs/interfaces.md.

    python -m jepa_pilot.rollout --run NAME [--step S] --set VAL          for selection: latents and positions only
    python -m jepa_pilot.rollout --run NAME --step S --set P20 R20        test sets: refused until results/selection.json exists

Everything runs in float32 with models in eval mode. Existing files are skipped; the missing ones are computed together, one step at a time.
Results don't depend on which sequences share a batch (up to float rounding).
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import Callable

import numpy as np
import torch
from torch import Tensor

from . import constants as C
from . import io, paths
from .decoder import AGAIN, Decoder, catch_signals, device, roundtrip_errors
from .io import Rollout
from .linear import LinearProbe
from .model import WorldModel, encode_frames, load_model
from .probes import kept_steps

PIECE, STARTS = 64, range(0, 385, 64)      # VAL pieces
LATENT_ARMS = ("jepa_latent", "jepa_pixel", "jepa_oncetrip", "jepa_noise")


# ------------------------------------------------------------------------------------------------ the four feedback paths
def donor_errors(errors: list[np.ndarray]) -> list[np.ndarray]:
    """For each sequence, the round-trip errors [T,192] of the next one in the list. They give the noise arm its directions.

    A real round-trip error repeats from step to step (correlation about 0.5-0.8 between neighbours). Independent noise averages out instead, so
    against it any repeated error looks harmful. Another sequence's errors have the same persistence but fit the wrong picture."""
    if len(errors) < 2:
        raise SystemExit("the noise arm needs at least two sequences")
    return errors[1:] + errors[:1]


def matched_noise(z: Tensor, roundtrip: Callable[[Tensor], Tensor], direction: Tensor) -> Tensor:
    """z plus a disturbance exactly as long as z's own round-trip error, so only its content differs, not its size."""
    size, length = (roundtrip(z) - z).norm(dim=-1, keepdim=True), direction.norm(dim=-1, keepdim=True)
    return z + direction * (size / length.clamp_min(1e-12))


@torch.no_grad()
def run_arm(arm: str, model: WorldModel, z_real: Tensor, actions: Tensor, roundtrip=None, directions: Tensor | None = None) -> Tensor:
    """z_real: latents of the real context frames [B,4,192]; actions [B,T]; roundtrip(z) = E(D(z)) -> latents [B,T,192].

    The first four are the context the model was given. Later ones are its predictions, before anything is done to them.
    """
    def disturb(z: Tensor, t: int) -> Tensor:
        return matched_noise(z, roundtrip, directions[:, t]) if arm == "jepa_noise" else roundtrip(z)

    assert arm in LATENT_ARMS, arm
    ctx = z_real if arm == "jepa_latent" else torch.stack([disturb(z_real[:, t], t) for t in range(C.CTX)], 1)
    return model.rollout(ctx, actions, feedback=disturb if arm in ("jepa_pixel", "jepa_noise") else None)


# ------------------------------------------------------------------------------------------------ helpers
def need(path, command: str):
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run first: python -m jepa_pilot.{command}")
    return path


def missing(set_name: str, arm: str, run: str, items: list, force: bool) -> list:
    """The real rollouts whose counterpart in this arm still has to be made."""
    return [r for r in items if force or not paths.rollout_file(set_name, arm, run, r.seed, r.t0).exists()]


def positions_from(probe: LinearProbe, Z: np.ndarray) -> np.ndarray:
    return probe(Z).reshape(len(Z), len(C.OBJECTS), 2)      # probe columns: player x,y, opponent x,y


def like(r: Rollout, arm: str, run: str, positions, latents=None, frames=None) -> Rollout:
    return Rollout(r.seed, arm, run, r.actions, positions, latents, frames, r.t0, r.policy)


# ------------------------------------------------------------------------------------------------ validation pieces
def val_pieces(d: io.Dataset) -> tuple[list[Rollout], np.ndarray]:
    """64-step pieces of the validation episodes as `real` rollouts (tracker labels, no frames), and the dataset row where each starts."""
    pieces, rows = [], []
    for e in d.episodes(C.VAL):
        for t0 in STARTS:
            if t0 + PIECE <= d.ep_len[e]:
                i = int(d.ep_offset[e]) + t0
                pos = d.labels[i:i + PIECE][:, C.TRK_COLUMNS].reshape(PIECE, len(C.OBJECTS), 2)
                pieces.append(Rollout(int(d.ep_seed[e]), "real", "real", d.action[i:i + PIECE], pos, t0=t0, policy=int(d.ep_policy[e])))
                rows.append(i)
    if not pieces or len({(p.seed, p.t0) for p in pieces}) != len(pieces):
        raise SystemExit("the dataset has no validation episode of 64 steps, or two validation episodes share a seed")
    return pieces, np.array(rows)


def run_val(run: str, steps: list[int], force: bool, stop, dev: str) -> int:
    d = io.read_dataset()
    pieces, rows = val_pieces(d)
    for r in missing("VAL", "real", "real", pieces, force):
        io.save_rollout("VAL", r)
    ctx = d.pixels[rows[:, None] + np.arange(C.CTX)]
    for step in steps:
        label = paths.run_label(run, step)
        todo = missing("VAL", "jepa_latent", label, pieces, force)
        if not todo:
            print(f"VAL {label}: complete, skipped", flush=True)
            continue
        if stop():
            return AGAIN
        probe = LinearProbe.load(need(paths.eval_dir(run, step) / "probe.npz", f"probes --run {run} --step {step}"))
        model = load_model(paths.checkpoint(run, step), dev)
        frames = np.concatenate([ctx[i] for i, r in enumerate(pieces) if any(r is q for q in todo)])
        z = torch.as_tensor(encode_frames(model, frames), device=dev).view(len(todo), C.CTX, -1)
        Z = run_arm("jepa_latent", model, z, torch.as_tensor(np.stack([r.actions for r in todo]), device=dev)).cpu().numpy()
        for r, zz in zip(todo, Z):
            io.save_rollout("VAL", like(r, "jepa_latent", label, positions_from(probe, zz), zz))
        print(f"VAL {label}: {len(todo)} pieces", flush=True)
    return 0


# ------------------------------------------------------------------------------------------------ test sets
def check_selection(run: str, step: int | None) -> None:
    """P20 and R20 may only be scored after the checkpoint was chosen on validation episodes."""
    f = paths.results() / "selection.json"
    if not f.exists():
        raise SystemExit(f"refusing to touch the test sets: {f} doesn't exist yet (python -m jepa_pilot.tracking_eval select --stage final)")
    sel = io.read_json(f)
    if step != sel["step"] or run not in sel["runs"]:
        raise SystemExit(f"refusing: {f} selected step {sel['step']} of {sel['runs']}, not step {step} of {run}")


def complete_diamond_runs(name: str, n: int) -> list[str]:
    return [r for r in io.list_runs(name, "diamond") if len(list(paths.rollout_dir(name, "diamond", r).glob("s*_t*.npz"))) == n]


def run_test_set(name: str, run: str, step: int, n: int, force: bool, stop, dev: str) -> int:
    label, ev = paths.run_label(run, step), paths.eval_dir(run, step)
    probe = LinearProbe.load(need(ev / "probe.npz", f"probes --run {run} --step {step}"))
    dec = Decoder.load(need(ev / "decoder.pt", f"decoder --run {run} --step {step}"), dev)
    model = load_model(paths.checkpoint(run, step), dev)
    real = io.load_rollouts(name, "real", "real", expect=n)
    T = len(real[0].actions)
    assert all(len(r.actions) == T and r.frames is not None for r in real), f"{name}/real: unequal lengths or missing frames"
    z_real = {r.seed: encode_frames(model, r.frames) for r in real}
    roundtrip = lambda z: model.encode(dec.frames(z)).float()
    ruler = lambda frames: dec.decode(encode_frames(model, frames))

    for arm in ("jepa_real", *LATENT_ARMS):
        todo = missing(name, arm, label, real, force)
        if stop():
            return AGAIN
        if not todo:
            continue
        began = time.time()
        Z = np.stack([z_real[r.seed] for r in todo])
        if arm != "jepa_real":
            noise = None
            if arm == "jepa_noise":              # donors come from the full list, so a resumed job gives the same result
                donor = dict(zip(z_real, donor_errors([roundtrip_errors(model, dec, z) for z in z_real.values()])))
                noise = torch.as_tensor(np.stack([donor[r.seed] for r in todo]), device=dev)
            actions = torch.as_tensor(np.stack([r.actions for r in todo]), device=dev)
            Z = run_arm(arm, model, torch.as_tensor(Z[:, :C.CTX], device=dev), actions, roundtrip, noise).cpu().numpy()
        if not np.isfinite(Z).all():
            raise SystemExit(f"{name} {arm} {label}: the rollout diverged to non-finite latents")
        for r, z in zip(todo, Z):
            io.save_rollout(name, like(r, arm, label, positions_from(probe, z), z, dec.decode(z)))
        print(f"{name} {arm} {label}: {len(todo)} sequences in {time.time() - began:.0f} s", flush=True)

    # Baselines on the same ruler: one frame, shown at every step
    mean_frame = np.load(need(paths.baseline(), "data starts"))["mean_frame"]
    for arm, still in (("ruler_frozen", lambda r: r.frames[C.CTX - 1]), ("ruler_average", lambda r: mean_frame[r.policy])):
        for r in missing(name, arm, label, real, force):
            f = ruler(still(r)[None])
            io.save_rollout(name, like(r, arm, label, np.repeat(io.track_positions(f), T, 0), frames=np.repeat(f, T, 0)))

    for dr in complete_diamond_runs(name, n):
        if stop():
            return AGAIN
        if not missing(name, "diamond_ruler", f"{label}+{dr}", real, force):
            continue
        for r, g in zip(real, io.load_rollouts(name, "diamond", dr, expect=n)):
            if g.seed != r.seed or not np.array_equal(g.actions, r.actions):
                raise SystemExit(f"{name}/diamond/{dr} seed {g.seed}: seed or actions differ from the real sequence")
            if missing(name, "diamond_ruler", f"{label}+{dr}", [r], force):
                f = ruler(g.frames)
                io.save_rollout(name, like(r, "diamond_ruler", f"{label}+{dr}", io.track_positions(f), frames=f))
        print(f"{name} diamond_ruler {label}+{dr}: done", flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int)
    ap.add_argument("--set", nargs="+", required=True, choices=["VAL", "P20", "R20"], dest="sets")
    ap.add_argument("--sequences", type=int, default=20, help="how many P20 or R20 sequences must exist")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if set(a.sets) != {"VAL"}:
        check_selection(a.run, a.step)
    stop, dev = catch_signals(), device()
    for name in a.sets:
        if name == "VAL":
            rc = run_val(a.run, [a.step] if a.step is not None else kept_steps(a.run), a.force, stop, dev)
        else:
            rc = run_test_set(name, a.run, a.step, a.sequences, a.force, stop, dev)
        if rc:
            print("signal: finished rollouts are saved", flush=True)
            return rc
    # Checked last, so that the GPU work above is saved whatever DIAMOND's state. Running this command again adds only what is missing.
    for name in set(a.sets) - {"VAL"}:
        want = {f"r{k}" for k in range(C.N_DIAMOND_RUNS)} | ({"orig"} if name == "P20" else set())
        if absent := sorted(want - set(complete_diamond_runs(name, a.sequences))):
            raise SystemExit(f"{name}: DIAMOND rollouts {absent} are missing or incomplete, so their diamond_ruler arm is too. "
                             "Run jepa_pilot.diamond (orig: jepa_pilot.p1), then this command again.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
