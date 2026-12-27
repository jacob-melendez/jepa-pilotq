"""Train the world model: a plain loop around WorldModel.losses that can be killed at any point and continued.

    python -m jepa_pilot.train --config configs/final.toml --run final_s0 --set train.seed=0

Exit codes: 0 = DONE is written, 85 = saved, run the same command again, anything else = failure.
`step` always means "updates completed". Everything about a run at step k, CSV rows included, is in last.pt, so a resumed run
continues exactly there: whatever a killed job did after its last checkpoint is forgotten and done again.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import queue
import shutil
import signal
import sys
import threading
import time
import traceback
import uuid
import zlib
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from . import constants as C
from . import io, paths
from .linear import effective_rank, fit_linear_probe, probe_scores
from .model import WorldModel, build_model, save_checkpoint

SAVED = 85                                # exit code: saved, run me again
PROBE_FRAMES = {C.TRAIN: 2000, C.VAL: 1000}   # collapse check: frames per policy
PROBE_WINDOWS = 500                       # collapse check: validation windows per policy for the one-step loss
BN_BATCHES = 20                           # settled_batchnorm: how many batches, of the training batch size
TARGETS = {"player": ("trk_player_x", "trk_player_y"), "opponent": ("trk_opponent_x", "trk_opponent_y"),
           "clock": ("clock",), "scores": ("player_score", "opponent_score")}


def say(*a) -> None:
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------------ what the loop computes
@lru_cache(maxsize=1)
def _epoch_order(n: int, seed: int, epoch: int) -> np.ndarray:
    return np.random.default_rng([seed, epoch]).permutation(n)


def batch_index(n: int, batch: int, seed: int, step: int) -> np.ndarray:
    """Which of the n training windows make up the batch of update `step` (0-based). It depends on nothing else, so a resumed run
    sees the same batches. Every epoch is a new permutation; its last n % batch windows are left out."""
    epoch, i = divmod(step, n // batch)
    return _epoch_order(n, seed, epoch)[i * batch:(i + 1) * batch]


def learning_rate(step: int, steps: int, lr: float, warmup_frac: float) -> float:
    """Linear warmup from 0, then a cosine down to 0. `step` is 0-based."""
    w = max(1, int(warmup_frac * steps))
    return lr * (step / w if step < w else (1 + math.cos(math.pi * (step - w) / (steps - w))) / 2)


@contextmanager
def settled_batchnorm(model: WorldModel, px: torch.Tensor, act: torch.Tensor, starts: np.ndarray, batch: int):
    """Inside the block the model is in eval mode with BatchNorm statistics re-estimated on a fixed sample of training windows. After
    it, the running statistics, and so the training, are exactly as before.

    Why: eval mode uses running averages over roughly the last 10 batches. The encoder's output varies little between frames but its
    mean moves while the model learns, so those averages are out of date by many standard deviations until the learning rate gets
    close to 0. In a small run, the validation loss half-way was 2.79 with them and 0.19 without, and equal at the end. Checkpoints
    taken during training would look, and roll out, far worse than they are, and the choice between them would be meaningless.
    """
    bn = [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    old = [({k: b.clone() for k, b in m.named_buffers()}, m.momentum) for m in bn]
    model.eval()
    for m in bn:
        m.reset_running_stats()
        m.momentum = None   # plain average over the batches below
        m.train()
    rows = np.random.default_rng(1).choice(starts, (BN_BATCHES, batch))[..., None] + np.arange(C.CTX + 1)
    with torch.no_grad():   # no dropout and no SIGReg here, so torch's RNG isn't touched
        for r in torch.from_numpy(rows).to(px.device):
            z = model.encode(px[r].flatten(0, 1)).view(*r.shape, -1)
            model.predict(z[:, :-1], model.embed_actions(act[r[:, :-1]]))
    model.eval()
    try:
        yield
    finally:
        for m, (buffers, momentum) in zip(bn, old):
            for k, b in buffers.items():
                getattr(m, k).copy_(b)
            m.momentum = momentum
        model.train()


@torch.no_grad()
def collapse_check(model: WorldModel, d: io.Dataset, px: torch.Tensor, act: torch.Tensor) -> dict:
    """Does the embedding still contain the things we need, and does the predictor beat doing nothing?

    One linear probe per target is fitted on training frames of both policies and scored on validation frames of each policy.
    The sample is the same at every step and in every run. Nothing here draws from torch's RNG.
    """
    assert not model.training
    rng = np.random.default_rng(0)
    pick = lambda rows, n: np.sort(rng.choice(rows, min(n, len(rows)), replace=False))

    def encode(rows: np.ndarray) -> torch.Tensor:
        return torch.cat([model.encode(px[torch.from_numpy(rows[i:i + 512]).to(px.device)]).float() for i in range(0, len(rows), 512)])

    rows = {(s, p): pick(d.frames(s, p), n) for s, n in PROBE_FRAMES.items() for p in (C.AGENT, C.RANDOM)}
    Z = {k: encode(r).cpu().numpy() for k, r in rows.items()}
    out: dict = {}

    rank = effective_rank(np.concatenate([Z[C.VAL, p] for p in (C.AGENT, C.RANDOM)]))
    out["rank_participation"], out["rank_entropy"] = rank["participation"], rank["entropy"]

    # One-step prediction error at all 4 context lengths, as in the training loss, against "the next latent equals this one"
    err = {}
    for p, name in enumerate(C.POLICIES):
        w = pick(d.windows(C.CTX + 1, C.VAL, p), PROBE_WINDOWS)[:, None] + np.arange(C.CTX + 1)
        z = encode(w.ravel()).view(len(w), C.CTX + 1, -1)
        a = act[torch.from_numpy(w[:, :C.CTX]).to(act.device)]
        pred = model.predict(z[:, :-1], model.embed_actions(a)).float()
        err[name] = (pred - z[:, 1:]).pow(2).mean().item(), (z[:, :-1] - z[:, 1:]).pow(2).mean().item()
    ratio = lambda e: e[0] / e[1] if e[1] > 0 else float("nan")
    mean = np.mean(list(err.values()), 0)
    out["val_pred"], out["val_pred_over_copy"] = float(mean[0]), float(ratio(mean))

    Ztr = np.concatenate([Z[C.TRAIN, p] for p in (C.AGENT, C.RANDOM)])
    ytr = d.labels[np.concatenate([rows[C.TRAIN, p] for p in (C.AGENT, C.RANDOM)])]
    probes = {t: fit_linear_probe(Ztr, ytr[:, C.label_columns(*cols)]) for t, cols in TARGETS.items()}
    for p, name in enumerate(C.POLICIES):
        out[f"{name}_pred_over_copy"] = ratio(err[name])
        for t, cols in TARGETS.items():
            s = probe_scores(d.labels[rows[C.VAL, p]][:, C.label_columns(*cols)], probes[t](Z[C.VAL, p]))
            out |= {f"{name}_{c.removeprefix('trk_')}_r2": r for c, r in zip(cols, s["r2"])}
            if t in ("player", "opponent"):   # distance in pixels: both axes together
                out[f"{name}_{t}_rmse_px"] = math.hypot(*s["rmse"])
    return out


# ------------------------------------------------------------------------------------------------ bookkeeping
def write_csv(path: Path, rows: list[dict]) -> None:
    """Rewrites the whole file: it is small, and this way it can't hold half a line or a row from a forgotten step."""
    if rows:
        with io.atomic(path) as tmp, open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


class Wandb:
    """Offline W&B in a daemon thread. The training loop only puts rows in a queue, so W&B can neither raise into it nor block it."""

    def __init__(self, run: Path, cfg: dict):
        self.q: queue.Queue = queue.Queue()
        idf = run / "wandb_id"
        if not idf.exists():
            with io.atomic(idf) as tmp:
                tmp.write_text(uuid.uuid4().hex[:12])
        self.t = threading.Thread(target=self._work, args=(run, cfg, idf.read_text()), daemon=True)
        self.t.start()

    def _work(self, run: Path, cfg: dict, id_: str) -> None:
        try:
            import wandb
            r = wandb.init(project="jepa-pilot", name=run.name, id=id_, resume="allow", mode="offline", dir=str(run), config=cfg,
                           settings=wandb.Settings(console="off", quiet=True, disable_git=True, save_code=False))
            while (item := self.q.get()) is not None:
                r.log(item[1], step=item[0])
            r.finish()
        except BaseException as e:   # some W&B errors aren't Exceptions
            say(f"W&B stopped ({type(e).__name__}: {e}); training and the CSV files are not affected")

    def close(self) -> None:
        self.q.put(None)
        self.t.join(timeout=20)   # Slurm kills 30 s after SIGTERM


def check_config(cfg: dict) -> None:
    t, g = cfg["train"], cfg["log"]
    bad = [m for ok, m in [(t["amp"] in ("bf16", "none"), "train.amp must be bf16 or none"),
                           (g["wandb"] in ("offline", "off"), "log.wandb must be offline or off"),
                           (all(0 < k <= 1 for k in g["keep"]), "log.keep must be fractions in (0, 1]"),
                           (min(t["steps"], t["batch"], g["every"], g["probe_every"]) >= 1, "steps, batch, every, probe_every must be >= 1"),
                           (int(t["warmup_frac"] * t["steps"]) < t["steps"], "train.warmup_frac must be below 1")] if not ok]
    if bad:
        sys.exit("bad config: " + "; ".join(bad))


def refuse_if_different(have: dict, want: dict, where: Path) -> None:
    keys = sorted({(s, k) for c in (have, want) for s in c for k in c[s]})
    get = lambda c, s, k: c.get(s, {}).get(k, "(absent)")
    diff = [f"  {s}.{k}: the run has {get(have, s, k)}, this command asks for {get(want, s, k)}"
            for s, k in keys if get(have, s, k) != get(want, s, k)]
    if diff:
        sys.exit("\n".join([f"{where} belongs to a run with another config. Use another --run name. To train it anew, "
                            "delete the folder; its validation rollouts are then deleted too.", *diff]))


# ------------------------------------------------------------------------------------------------ the run
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True, help="folder name under $WORK/runs")
    ap.add_argument("--set", nargs="+", action="extend", default=[], metavar="sec.key=val")
    ap.add_argument("--stop-after-minutes", type=float, default=math.inf, metavar="M",
                    help="act as if SIGUSR1 arrived after M minutes of training")
    ap.add_argument("--force", action="store_true",
                    help="delete a finished run and start over (an unfinished one is continued, so a requeued job can keep this flag)")
    args = ap.parse_args(argv)

    stop: list[str] = []   # the handler only takes a note; the loop acts on it between two steps
    for s in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(s, lambda n, _: stop.append(signal.Signals(n).name))

    cfg = json.loads(json.dumps(io.load_config(args.config, args.set)))   # as it reads back from config.json
    check_config(cfg)
    run, tc, lc = paths.run_dir(args.run), cfg["train"], cfg["log"]
    done, last = run / "DONE", paths.checkpoint(args.run)
    again = args.force and done.exists()
    if again or not (last.exists() or done.exists()):   # starting from nothing
        io.drop_rollouts(args.run)
    if again:
        shutil.rmtree(run)
    if (run / "config.json").exists():
        refuse_if_different(io.read_json(run / "config.json"), cfg, run)
    if done.exists():
        say(f"{args.run} is already done")
        return 0
    io.write_json(run / "config.json", cfg)
    for f in run.glob(".*.tmp*"):   # half-written files of a killed job
        f.unlink()

    # ---- data: one copy of the pixels, on the GPU if there is one (on a CPU, `px` shares the numpy array's memory)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = io.read_dataset()
    starts = d.windows(C.CTX + 1, C.TRAIN)
    data_id = {"frames": len(d.action), "windows": len(starts), "crc": zlib.crc32(d.labels.tobytes(), zlib.crc32(d.action.tobytes()))}
    px, act = torch.from_numpy(d.pixels).to(dev), torch.from_numpy(d.action).to(dev)
    d.pixels = None
    if len(starts) < tc["batch"]:
        sys.exit(f"only {len(starts)} training windows for batches of {tc['batch']}")

    # ---- model, optimiser and, if there is one, the checkpoint
    torch.manual_seed(tc["seed"])   # covers the weights, dropout and SIGReg's projections, on CPU and GPU
    model = build_model(cfg).to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    step, seconds, log, probes = 0, 0.0, [], []
    if last.exists():
        try:
            ck = torch.load(last, map_location="cpu", weights_only=False)
            step, seconds, log, probes = ck["step"], ck["seconds"], ck["log"], ck["probes"]
        except Exception as e:
            sys.exit(f"{last} can't be read ({type(e).__name__}: {e}).\nNot starting from scratch by myself: delete the file to do that.")
        refuse_if_different(ck["config"], cfg, last)
        if ck["data"] != data_id:
            sys.exit(f"{paths.dataset()} changed since this run started: {ck['data']} -> {data_id}. Delete {run} to train on the new data.")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["rng"]["cpu"])
        if dev.type == "cuda" and ck["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state(ck["rng"]["cuda"])
        del ck
    write_csv(run / "log.csv", log)
    write_csv(run / "probes.csv", probes)

    steps, amp = tc["steps"], tc["amp"] == "bf16" and dev.type == "cuda"
    keep = {max(1, round(f * steps)) for f in lc["keep"]}
    say(f"{args.run}: {'resuming at' if step else 'starting at'} step {step}/{steps} on {dev}, amp={'bf16' if amp else 'none'}, "
        f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, {len(starts)} training windows = "
        f"{len(starts) // tc['batch']} steps per epoch, {px.nbytes / 1e9:.2f} GB of pixels, keeping steps {sorted(keep)}")
    wb = Wandb(run, cfg) if lc["wandb"] == "offline" else None

    offsets = torch.arange(C.CTX + 1)
    began = saved = row_t = time.monotonic()
    row_step, paused, before = step, 0.0, seconds   # `paused`: time since the last row that wasn't training
    values = None                                   # pred, sigreg, loss, grad norm of the latest update, still on the GPU

    def finite_values() -> list[float]:
        """Reading them waits for the GPU, so this happens only before something is written. A bad update can't hide until then:
        it leaves non-finite weights behind, and every later loss is non-finite too."""
        v = values.tolist()
        if not all(map(math.isfinite, v)):
            sys.exit(f"step {step}: not finite: pred, sigreg, loss, grad norm = {v}. Nothing was saved since the last checkpoint.")
        return v

    def save() -> None:
        rng = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state() if dev.type == "cuda" else None}
        save_checkpoint(last, model, step, opt.state_dict(), rng,
                        {"log": log, "probes": probes, "seconds": before + time.monotonic() - began, "data": data_id})

    def probe() -> None:   # call inside settled_batchnorm
        probes.append({"step": step, **collapse_check(model, d, px, act)})
        write_csv(run / "probes.csv", probes)
        r = probes[-1]
        say(f"  probe {step}: player rmse {r['agent_player_rmse_px']:.2f} px agent / {r['random_player_rmse_px']:.2f} random, "
            f"rank {r['rank_entropy']:.0f}, one-step loss / copy-last {r['val_pred_over_copy']:.3f}")
        if wb:
            wb.q.put((step, {f"probe/{k}": v for k, v in r.items() if k != "step"}))

    def speed() -> str:
        if not log:
            return "too few steps to measure the speed"
        total = (before + time.monotonic() - began) / step * steps / 3600   # includes probes and checkpoints
        return f"measured {np.median([r['steps_per_s'] for r in log]):.2f} steps/s, projected total {total:.2f} h for {steps} steps"

    if not probes:   # the untrained network is the reference, and a broken probe shows up now rather than after 2000 steps
        t = time.monotonic()
        with settled_batchnorm(model, px, act, starts, tc["batch"]):
            probe()
        paused += time.monotonic() - t

    while step < steps:
        now = time.monotonic()
        if now - began > args.stop_after_minutes * 60:
            stop.append("--stop-after-minutes")
        if stop or now - saved > lc["save_minutes"] * 60:
            if values is not None:
                finite_values()
            save()
            saved = time.monotonic()
            paused += saved - now
        if stop:
            say(f"{stop[0]}: saved at step {step}/{steps}; {speed()}")
            if wb:
                wb.close()
            return SAVED

        rows = (torch.from_numpy(starts[batch_index(len(starts), tc["batch"], tc["seed"], step)])[:, None] + offsets).to(dev)
        lr = learning_rate(step, steps, tc["lr"], tc["warmup_frac"])
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast(dev.type, torch.bfloat16, enabled=amp):
            out = model.losses(px[rows], act[rows])
            loss = out["pred"] + tc["sigreg_weight"] * out["sigreg"]
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        values = torch.stack([x.detach().float() for x in (out["pred"], out["sigreg"], loss, norm)])
        step += 1

        if step % lc["every"] == 0 or step == steps:
            v, now = finite_values(), time.monotonic()
            log.append({"step": step, "lr": lr, **dict(zip(("pred", "sigreg", "loss", "grad_norm"), v)),
                        "steps_per_s": round((step - row_step) / max(now - row_t - paused, 1e-9), 3)})
            write_csv(run / "log.csv", log)
            row_step, row_t, paused = step, now, 0.0
            say(f"step {step}/{steps} lr {lr:.2e} pred {v[0]:.5f} sigreg {v[1]:.4f} grad {v[3]:.3f}  {log[-1]['steps_per_s']:.2f} steps/s")
            if wb:
                wb.q.put((step, {f"train/{k}": x for k, x in log[-1].items() if k != "step"}))
        t = time.monotonic()
        due = step % lc["probe_every"] == 0 or step == steps
        if due or step in keep:
            finite_values()
            with settled_batchnorm(model, px, act, starts, tc["batch"]):
                if step in keep:   # for evaluation only, so with the settled statistics; last.pt has the running ones
                    save_checkpoint(paths.checkpoint(args.run, step), model, step)
                if due:
                    probe()
        paused += time.monotonic() - t

    save()
    say(f"finished; {speed()}")
    if wb:
        wb.close()
    io.write_json(done, {"step": step, "hours": (before + time.monotonic() - began) / 3600, "kept": sorted(keep),
                         "log": log[-1], "probe": probes[-1]})
    return 0


def _run_and_exit() -> None:
    """Leave with os._exit: W&B's own exit hook waits forever if its helper process is stuck, which would hold the GPU after DONE."""
    try:
        code = main()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else 1
        if code and not isinstance(e.code, int):
            print(e.code, file=sys.stderr)
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush(), sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    _run_and_exit()
