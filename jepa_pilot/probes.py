"""How well can positions be read from a real frame's latent? Linear probe (used everywhere) and a small MLP probe (comparison only).

    python -m jepa_pilot.probes --run NAME [--step S]

Fitted on training episodes against Project 1's tracker, which is also the truth in scoring. Scored on validation episodes, per policy.
Writes eval/<step>/{probe.npz,probe_mlp.pt,probes.json}. Without --step: every kept checkpoint.
"""
from __future__ import annotations

import argparse
import re
import sys

import numpy as np
import torch
from torch import nn

from . import constants as C
from . import io, paths
from .decoder import AGAIN, catch_signals, device
from .linear import LinearProbe, effective_rank, fit_linear_probe, probe_scores
from .model import encode_frames, load_model

RAM_COLUMNS = C.label_columns("player_x", "player_y", "opponent_x", "opponent_y")
GAME_STATE = ("clock", "player_score", "opponent_score")
MAX_ERR_PX, MIN_R2 = 1.5, 0.8    # PLAN section 9, December 28


def kept_steps(run: str) -> list[int]:
    steps = sorted(int(re.fullmatch(r"step_(\d+)", p.stem)[1]) for p in paths.run_dir(run).glob("step_*.pt"))
    if not steps:
        raise SystemExit(f"no kept checkpoint (step_*.pt) in {paths.run_dir(run)}")
    return steps


# ------------------------------------------------------------------------------------------------ probes
def fit_position_probe(Z: np.ndarray, y: np.ndarray) -> LinearProbe:
    """y [N,4]: player x,y, opponent x,y. Each boxer gets its own fit, so a frame where the tracker misses one still counts for the other."""
    p = [fit_linear_probe(Z, y[:, k:k + 2]) for k in (0, 2)]
    return LinearProbe(np.concatenate([q.W for q in p], 1), np.concatenate([q.b for q in p]))


class MLPProbe(nn.Module):
    """[B,192] -> [B,4] pixels, same output order as the linear probe."""

    def __init__(self, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(C.EMBED, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 4))
        for name, n in (("z_mean", C.EMBED), ("z_std", C.EMBED), ("y_mean", 4), ("y_std", 4)):
            self.register_buffer(name, torch.ones(n))

    def forward(self, z):
        return self.net((z - self.z_mean) / self.z_std) * self.y_std + self.y_mean

    @torch.no_grad()
    def predict(self, Z: np.ndarray) -> np.ndarray:
        return self(torch.as_tensor(Z, device=self.z_mean.device)).cpu().numpy()

    @classmethod
    def load(cls, path, device="cpu") -> "MLPProbe":
        p = cls()
        p.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return p.to(device).eval()


def fit_mlp_probe(Z: np.ndarray, y: np.ndarray, held_out: np.ndarray, dev: str, epochs: int = 100, patience: int = 8) -> MLPProbe:
    """Early stopping on the rows marked `held_out`, which are whole training episodes."""
    torch.manual_seed(0)
    rng, probe = np.random.default_rng(0), MLPProbe().to(dev)
    fit = np.flatnonzero(~held_out)
    for name, v in (("z_mean", Z[fit].mean(0)), ("z_std", Z[fit].std(0) + 1e-6), ("y_mean", np.nanmean(y[fit], 0)), ("y_std", np.nanstd(y[fit], 0) + 1e-6)):
        getattr(probe, name)[:] = torch.as_tensor(v)
    Zt, yt, held = torch.as_tensor(Z, device=dev), torch.as_tensor(y, device=dev), torch.as_tensor(np.flatnonzero(held_out), device=dev)
    opt = torch.optim.AdamW(probe.parameters(), 1e-3, weight_decay=1e-2)

    def loss(rows):
        e = (probe(Zt[rows]) - yt[rows]) / probe.y_std
        ok = torch.isfinite(yt[rows])
        return torch.where(ok, e, 0.0).pow(2).sum() / ok.sum().clamp_min(1)

    best, state, since = np.inf, None, 0
    for _ in range(epochs):
        for rows in np.array_split(rng.permutation(fit), max(1, len(fit) // 512)):
            opt.zero_grad()
            loss(torch.as_tensor(rows, device=dev)).backward()
            opt.step()
        with torch.no_grad():
            v = loss(held).item()
        if v < best:
            best, since, state = v, 0, {k: t.detach().clone() for k, t in probe.state_dict().items()}
        elif (since := since + 1) >= patience:
            break
    probe.load_state_dict(state)
    return probe.eval()


def hold_out_episodes(d: io.Dataset, share: float = 0.1) -> np.ndarray:
    """Mask over d.frames(TRAIN): about a tenth of the training episodes of each policy."""
    rng, held = np.random.default_rng(0), []
    for p in range(len(C.POLICIES)):
        e = d.episodes(C.TRAIN, p)
        if len(e) < 2:
            raise SystemExit(f"the MLP probe needs at least 2 training episodes of policy {C.POLICIES[p]}, found {len(e)}")
        held.extend(rng.choice(e, max(1, round(share * len(e))), replace=False))
    return np.concatenate([np.full(d.ep_len[e], e in held) for e in d.episodes(C.TRAIN)])


# ------------------------------------------------------------------------------------------------ scores
def position_scores(y: np.ndarray, yhat: np.ndarray) -> dict:
    """R2 and RMSE per coordinate [x, y] and the median distance in pixels, for each boxer."""
    out = {}
    for k, name in enumerate(C.OBJECTS):
        t, p = y[:, 2 * k:2 * k + 2], yhat[:, 2 * k:2 * k + 2]
        out[name] = {**probe_scores(t, p), "median_px_err": float(np.nanmedian(np.linalg.norm(t - p, axis=1)))}
    return out


def gate(s: dict) -> dict:
    p = s["player"]
    g = {"player_err_le_1.5px": p["median_px_err"] <= MAX_ERR_PX, "player_r2_ge_0.8": min(p["r2"]) >= MIN_R2}
    return {**g, "pass": all(g.values())}


def run_one(run: str, step: int, d: io.Dataset, dev: str) -> dict:
    out = paths.eval_dir(run, step)
    model = load_model(paths.checkpoint(run, step), dev)
    tr = d.frames(C.TRAIN)
    Z, y = encode_frames(model, d.pixels[tr]), d.labels[tr]
    linear = fit_position_probe(Z, y[:, C.TRK_COLUMNS])
    mlp = fit_mlp_probe(Z, y[:, C.TRK_COLUMNS], hold_out_episodes(d), dev)
    from_ram = fit_position_probe(Z, y[:, RAM_COLUMNS])
    state = {n: fit_linear_probe(Z, y[:, C.label_columns(n)]) for n in GAME_STATE}
    linear.save(out / "probe.npz")
    with io.atomic(out / "probe_mlp.pt") as tmp:
        torch.save(mlp.state_dict(), tmp)

    res, Z_val = {"run": run, "step": step, "n_train": len(tr)}, []
    for p, name in enumerate(C.POLICIES):
        va = d.frames(C.VAL, p)
        Zv, yv = encode_frames(model, d.pixels[va]), d.labels[va]
        Z_val.append(Zv)
        trk, ram = yv[:, C.TRK_COLUMNS], yv[:, RAM_COLUMNS]
        res[name] = {"linear": position_scores(trk, linear(Zv)), "mlp": position_scores(trk, mlp.predict(Zv)),
                     # cross-checks: the same linear probe scored against RAM, a probe fitted on RAM, and how far RAM and tracker disagree
                     "linear_vs_ram": position_scores(ram, linear(Zv)), "mlp_vs_ram": position_scores(ram, mlp.predict(Zv)),
                     "ram_fit_vs_ram": position_scores(ram, from_ram(Zv)), "ram_vs_tracker": position_scores(trk, ram),
                     "game_state_r2": {n: probe_scores(yv[:, C.label_columns(n)], q(Zv))["r2"][0] for n, q in state.items()}}
    res["effective_rank"] = effective_rank(np.concatenate(Z_val))
    res["gate"] = {k: gate(res["agent"][k]) for k in ("linear", "mlp")}
    io.write_json(out / "probes.json", res)      # last, so this file means all three are there
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    stop, dev, d = catch_signals(), device(), None
    for step in [a.step] if a.step is not None else kept_steps(a.run):
        files = [paths.eval_dir(a.run, step) / f for f in ("probes.json", "probe.npz", "probe_mlp.pt")]
        if not a.force and all(f.exists() for f in files):
            print(f"{a.run} step {step}: probes exist, skipped", flush=True)
            continue
        if stop():
            return AGAIN
        io.drop_rollouts(a.run, step)            # their positions came from the old probe
        for f in files:
            f.unlink(missing_ok=True)
        d = d or io.read_dataset()
        res = run_one(a.run, step, d, dev)
        for p in C.POLICIES:
            for k in ("linear", "mlp"):
                s = res[p][k]["player"]
                print(f"{a.run} step {step} {p} {k}: player error {s['median_px_err']:.2f} px, R2 {s['r2'][0]:.3f} {s['r2'][1]:.3f}", flush=True)
        print(f"  gate (linear, agent episodes): {res['gate']['linear']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
