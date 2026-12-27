import json
import os
import shutil
import signal
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from jepa_pilot import constants as C
from jepa_pilot import io, model, paths, synthetic, train
from jepa_pilot.model import build_model, load_model
from jepa_pilot.vendor.lewm.module import SIGReg

REPO = Path(__file__).parents[1]
BN = ("projector", "pred_proj")
TINY = str(REPO / "configs" / "tiny.toml")


@pytest.fixture
def run(workdir, monkeypatch):
    """run(name, "sec.key=val", ..., opts=[...]) trains on a small synthetic dataset in this process and returns the exit code."""
    synthetic.make_dataset(paths.dataset(), n_train=2, n_val=1, ep_len=40)
    monkeypatch.setattr(train, "BN_BATCHES", 3)
    old = {s: signal.getsignal(s) for s in (signal.SIGUSR1, signal.SIGTERM)}
    # One thread, as in the jobs. With more, about 1 in 14 runs rounds differently, interrupted or not, and "bit for bit" can't be tested.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(v, "1")
    yield lambda name, *sets, opts=(): train.main(["--config", TINY, "--run", name, *opts, "--set", "train.steps=20", "train.batch=4", *sets])
    for s, h in old.items():
        signal.signal(s, h)
    torch.set_num_threads(threads)


def final_state(name):
    ck = torch.load(paths.checkpoint(name), weights_only=False)
    opt = [v for s in ck["opt"]["state"].values() for v in s.values()]
    return [*ck["model"].values(), *opt, ck["rng"]["cpu"]], ck


def assert_same_run(a, b):
    """Weights, BatchNorm statistics, Adam moments, RNG and every logged number except the speed are bit-for-bit equal."""
    (x, ca), (y, cb) = final_state(a), final_state(b)
    assert len(x) == len(y) and all(torch.equal(i, j) for i, j in zip(x, y)) and ca["step"] == cb["step"]
    for f in ("log.csv", "probes.csv"):
        u, v = (pd.read_csv(paths.run_dir(n) / f).drop(columns="steps_per_s", errors="ignore") for n in (a, b))
        pd.testing.assert_frame_equal(u, v, check_exact=True)


# ------------------------------------------------------------------------------------------------ batches
def test_batch_order():
    n, batch = 103, 10
    epoch = lambda e, seed=0: np.concatenate([train.batch_index(n, batch, seed, s) for s in range(10 * e, 10 * e + 10)])
    for e in (0, 1, 7):
        assert len(set(epoch(e))) == 100 and epoch(e).max() < n
    assert set(epoch(0)) != set(epoch(1)) and not np.array_equal(epoch(0, 0), epoch(0, 1))
    later = train.batch_index(n, batch, 0, 57)          # asked in any order, the answer is the same
    train.batch_index(n, batch, 0, 3)
    assert np.array_equal(later, train.batch_index(n, batch, 0, 57))


def test_learning_rate():
    lr = [train.learning_rate(s, 1000, 5e-5, 0.01) for s in range(1000)]
    assert lr[0] == 0 and lr[5] == pytest.approx(2.5e-5) and max(lr) == lr[10] == 5e-5 and 0 < lr[-1] < 1e-9
    assert all(a >= b for a, b in zip(lr[10:], lr[11:]))


def test_only_training_windows_reach_the_model(run, monkeypatch):
    """The model must see exactly what the file holds: 5 consecutive frames of one training episode with their own actions. Each
    frame's row number is written into its pixels, so this doesn't rely on the trainer's own indexing."""
    with h5py.File(paths.dataset(), "r+") as f:
        px, action = f["pixels"][:], f["action"][:].argmax(1)
        px[:, 0, 0, 0], px[:, 0, 0, 1] = np.arange(len(px)) // 256, np.arange(len(px)) % 256
        f["pixels"][:] = px
        offset, split = f["ep_offset"][:], f["ep_split"][:]
    seen = []

    def spy(self, frames, actions):
        assert self.training
        rows = frames[:, :, 0, 0, 0].long() * 256 + frames[:, :, 0, 0, 1].long()
        assert np.array_equal(actions.numpy(), action[rows.numpy()])
        seen.append(rows.numpy())
        w = self.jepa.predictor.pos_embedding       # any cheap loss will do
        return {"pred": w.square().mean(), "sigreg": w.mean()}

    monkeypatch.setattr(train.WorldModel, "losses", spy)
    assert run("a", "train.steps=36", "train.batch=8") == 0                # two epochs of 144 windows
    seen = np.concatenate(seen)
    ep = np.searchsorted(offset, seen, side="right") - 1
    assert (np.diff(seen, axis=1) == 1).all() and (ep == ep[:, :1]).all() and (split[ep] == C.TRAIN).all()
    assert (np.unique(seen[:, 0], return_counts=True)[1] == 2).all() and len(np.unique(seen[:, 0])) == 4 * 36


def test_validation_data_does_not_influence_training(run):
    assert run("a") == 0
    with h5py.File(paths.dataset(), "r+") as f:
        val = np.concatenate([np.arange(o, o + n) for o, n, s in zip(f["ep_offset"], f["ep_len"], f["ep_split"]) if s == C.VAL])
        px, y = f["pixels"][:], f["labels"][:]
        px[val], y[val] = 255 - px[val], -y[val]
        f["pixels"][:], f["labels"][:] = px, y
    assert run("b") == 0
    x, y = final_state("a")[0], final_state("b")[0]
    assert all(torch.equal(i, j) for i, j in zip(x, y))
    assert not np.allclose(io.read_json(paths.run_dir("a") / "DONE")["probe"]["val_pred"],
                           io.read_json(paths.run_dir("b") / "DONE")["probe"]["val_pred"])


# ------------------------------------------------------------------------------------------------ stop and resume
def test_stopping_changes_nothing(run, capsys):
    """Cut into many pieces by --stop-after-minutes, a run gives the same weights and the same logs as in one piece."""
    assert run("whole", "log.probe_every=7") == 0
    codes = [run("cut", "log.probe_every=7", opts=["--stop-after-minutes", "0.003"])]
    while codes[-1] == 85 and len(codes) < 30:
        codes.append(run("cut", "log.probe_every=7", opts=["--stop-after-minutes", "0.003"]))
    assert codes[-1] == 0 and codes.count(85) >= 2
    assert_same_run("whole", "cut")
    assert list(pd.read_csv(paths.run_dir("cut") / "log.csv").step) == [5, 10, 15, 20]
    assert list(pd.read_csv(paths.run_dir("cut") / "probes.csv").step) == [0, 7, 14, 20]
    assert "projected total" in capsys.readouterr().out


def test_crash_loses_only_the_work_since_the_checkpoint(run, monkeypatch):
    """A hard kill after step 13 leaves log rows newer than last.pt (step 8). They must be redone, not duplicated."""
    assert run("whole") == 0
    index = train.batch_index

    def during_update(k, action):       # k is 0-based: update 7 completes step 8
        monkeypatch.setattr(train, "batch_index", lambda n, b, s, step: (action() if step == k else None, index(n, b, s, step))[1])

    def die():
        raise MemoryError("killed")

    during_update(7, lambda: os.kill(os.getpid(), signal.SIGUSR1))
    assert run("cut") == 85 and final_state("cut")[1]["step"] == 8
    during_update(13, die)
    with pytest.raises(MemoryError):
        run("cut")
    assert list(pd.read_csv(paths.run_dir("cut") / "log.csv").step) == [5, 10]
    (paths.run_dir("cut") / ".last.1.tmp.pt").write_bytes(b"half")     # what a kill during a save leaves
    monkeypatch.setattr(train, "batch_index", index)
    assert run("cut") == 0
    assert_same_run("whole", "cut")
    assert not list(paths.run_dir("cut").glob(".*"))


@pytest.mark.slow
@pytest.mark.parametrize("sig", [signal.SIGUSR1, signal.SIGTERM])
def test_signal_to_a_real_process(run, sig, workdir):
    """The way Slurm does it, with W&B on."""
    cmd = [sys.executable, "-m", "jepa_pilot.train", "--config", TINY, "--run"]
    sets = ["--set", "train.steps=60", "log.wandb=offline"]
    env = os.environ | {"PYTHONPATH": str(REPO)}
    assert subprocess.run([*cmd, "whole", *sets], env=env, cwd=workdir).returncode == 0
    p = subprocess.Popen([*cmd, "cut", *sets], env=env, cwd=workdir)
    log = paths.run_dir("cut") / "log.csv"
    while p.poll() is None and not log.exists():
        time.sleep(0.02)
    p.send_signal(sig)
    assert p.wait(60) == 85 and not (paths.run_dir("cut") / "DONE").exists()
    assert 5 <= final_state("cut")[1]["step"] < 60
    id_ = (paths.run_dir("cut") / "wandb_id").read_text()
    assert subprocess.run([*cmd, "cut", *sets], env=env, cwd=workdir).returncode == 0
    assert_same_run("whole", "cut")
    offline = list((paths.run_dir("cut") / "wandb").glob("offline-run-*"))
    assert len(offline) == 2 and all(f.name.endswith(id_) for f in offline)


# ------------------------------------------------------------------------------------------------ refusals and exit codes
def test_done_and_kept_checkpoints(run, monkeypatch):
    assert run("a") == 0
    d = paths.run_dir("a")
    done = json.loads((d / "DONE").read_text())
    assert done["step"] == 20 and done["kept"] == [10, 20]
    assert sorted(p.name for p in d.glob("step_*.pt")) == ["step_0000010.pt", "step_0000020.pt"]
    m, last = load_model(paths.checkpoint("a", 20)), final_state("a")[1]["model"]
    changed = {k for k, v in m.state_dict().items() if not torch.equal(v, last[k])} - {f"jepa.{p}.net.1.num_batches_tracked" for p in BN}
    assert m.step == 20 and changed == {f"jepa.{p}.net.1.running_{s}" for p in BN for s in ("mean", "var")}   # the weights are the same
    before = (d / "DONE").stat().st_mtime_ns
    monkeypatch.setattr(io, "read_dataset", lambda: pytest.fail("a finished run must not load the data"))
    assert run("a") == 0 and (d / "DONE").stat().st_mtime_ns == before
    monkeypatch.undo()


def test_force_redoes_a_finished_run_only(run):
    assert run("a", opts=["--stop-after-minutes", "0"]) == 85
    first = final_state("a")[1]["step"]
    assert run("a", opts=["--force", "--stop-after-minutes", "0"]) == 85
    assert final_state("a")[1]["step"] >= first     # continued, not restarted: a requeued job keeps its --force
    assert run("a") == 0 and run("a", opts=["--force", "--stop-after-minutes", "0"]) == 85


@pytest.mark.parametrize("how", ["--force", "folder deleted"])
def test_a_new_model_never_keeps_the_old_ones_rollouts(run, how):
    """Rollouts are skipped if they exist, so those of an earlier model with the same name would be scored as the new one's."""
    def put(*where):
        f = paths.rollout_file(*where, 1000)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.touch()
        return f
    again = lambda: run("a", "train.sigreg_weight=30", opts=["--force"]) if how == "--force" else (shutil.rmtree(paths.run_dir("a")), run("a"))[1]
    assert run("a") == 0
    old, others = put("VAL", "jepa_latent", "a@0000020"), [put("VAL", "real", "real"), put("VAL", "jepa_latent", "ab@0000020")]
    assert run("a") == 0 and old.exists()        # nothing is trained, nothing is deleted
    assert again() == 0 and not old.exists() and all(f.exists() for f in others)
    test = put("P20", "diamond_ruler", "a@0000020+r0")
    before = final_state("a")[1]["config"]
    with pytest.raises(SystemExit, match="already scored"):
        run("a", opts=["--force"])
    assert test.exists() and final_state("a")[1]["config"] == before       # refused before anything was deleted


def test_other_config_is_refused(run):
    assert run("a") == 0
    with pytest.raises(SystemExit, match=r"train.lr: the run has 0.001, this command asks for 0.002"):
        run("a", "train.lr=2e-3")


def test_bad_checkpoint_or_new_data_is_refused(run):
    assert run("a", opts=["--stop-after-minutes", "0.002"]) == 85
    f = paths.checkpoint("a")
    good = f.read_bytes()
    for bad in (good[:len(good) // 2], b""):
        f.write_bytes(bad)
        with pytest.raises(SystemExit, match="can't be read"):
            run("a")
        assert f.read_bytes() == bad
    f.write_bytes(good)
    with h5py.File(paths.dataset(), "r+") as h:
        h["action"][:] = np.roll(h["action"][:], 1, 1)
    with pytest.raises(SystemExit, match="changed since this run started"):
        run("a")


def test_non_finite_loss_stops_without_saving(run, monkeypatch):
    losses = train.WorldModel.losses

    def spoiled(self, x, a):
        out = losses(self, x, a)
        self.n = getattr(self, "n", 0) + 1
        return out | {"pred": out["pred"] * (float("nan") if self.n == 9 else 1)}

    monkeypatch.setattr(train.WorldModel, "losses", spoiled)
    with pytest.raises(SystemExit, match="step 10: not finite"):   # update 9 went wrong, noticed at the next CSV row
        run("a")
    assert not paths.checkpoint("a").exists() and not list(paths.run_dir("a").glob("step_*")) and not (paths.run_dir("a") / "DONE").exists()


def test_broken_wandb_does_not_matter(run, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "wandb", None)      # import wandb now raises
    assert run("a", "log.wandb=offline") == 0
    assert "W&B stopped" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------ what is computed
def test_probing_does_not_disturb_training(run, monkeypatch):
    assert run("a", "log.probe_every=3") == 0
    monkeypatch.setattr(train, "collapse_check", lambda *a: {k: 0.0 for k in
                        ("agent_player_rmse_px", "random_player_rmse_px", "rank_entropy", "val_pred_over_copy")})
    monkeypatch.setattr(train, "settled_batchnorm", lambda *a: nullcontext())
    assert run("b", "log.probe_every=3") == 0
    x, y = final_state("a")[0], final_state("b")[0]
    assert len(x) == len(y) and all(torch.equal(i, j) for i, j in zip(x, y))


def test_seed_changes_the_initial_weights(run):
    assert run("a", "train.steps=1") == run("a2", "train.steps=1") == run("b", "train.steps=1", "train.seed=1") == 0   # lr is 0 at step 0
    w = {n: final_state(n)[1]["model"]["jepa.predictor.pos_embedding"] for n in ("a", "a2", "b")}
    assert torch.equal(w["a"], w["a2"]) and not torch.equal(w["a"], w["b"])


class KnownModel(torch.nn.Module):
    """A 'model' whose latent is the true state plus noise and whose predictor is perfect, up to `error`."""

    def __init__(self, d, error=0.0):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.z = torch.randn(len(d.action), C.EMBED, generator=g) * 0.01
        self.z[:, :2] = torch.from_numpy(d.labels[:, C.TRK_COLUMNS[:2]])
        self.error = error

    def encode(self, frames):
        return self.z[frames[:, 0, 0, 0].long() * 256 + frames[:, 0, 0, 1].long()]

    def embed_actions(self, a):
        return a

    def predict(self, z, a):
        nearest = torch.cdist(z.reshape(-1, C.EMBED).double(), self.z.double()).argmin(1).view(z.shape[:2])
        return self.z[nearest + 1] + self.error


def test_collapse_check_on_known_answers(workdir):
    synthetic.make_dataset(paths.dataset(), n_train=5, n_val=1, ep_len=200)   # the probe needs many more frames than 192
    d = io.read_dataset()
    n = len(d.action)
    px = np.zeros((n, 64, 64, 3), np.uint8)
    px[:, 0, 0, 0], px[:, 0, 0, 1] = np.arange(n) // 256, np.arange(n) % 256
    m = KnownModel(d, error=0.5).eval()
    r = train.collapse_check(m, d, torch.from_numpy(px), torch.from_numpy(d.action))
    for p in C.POLICIES:
        assert r[f"{p}_player_x_r2"] > 0.99 and r[f"{p}_player_rmse_px"] < 0.3 and r[f"{p}_opponent_x_r2"] < 0.5
        assert r[f"{p}_clock_r2"] < 0.5
    assert r["val_pred"] == pytest.approx(0.25, abs=1e-4)
    assert 1 < r["rank_participation"] < 2.1 and 1 < r["rank_entropy"] < 2.3     # two large directions, 190 tiny ones
    w = np.concatenate([d.windows(5, C.VAL, p) for p in (0, 1)])
    copy = np.mean([(m.z[w + i + 1] - m.z[w + i]).pow(2).mean().item() for i in range(4)])
    assert r["val_pred_over_copy"] == pytest.approx(0.25 / copy, rel=1e-3)


def test_settled_batchnorm(workdir):
    """Stale running statistics are replaced by those of the training data inside the block, and are back afterwards."""
    synthetic.make_dataset(paths.dataset(), n_train=2, n_val=1, ep_len=40)
    d = io.read_dataset()
    px, act, starts = torch.from_numpy(d.pixels), torch.from_numpy(d.action), d.windows(5, C.TRAIN)
    torch.manual_seed(0)
    m = build_model(io.load_config(TINY)).train()
    norms = {n: getattr(m.jepa, n).net[1] for n in BN}
    for b in norms.values():
        b.running_mean += 5
    before, rng, seen = {k: v.clone() for k, v in m.state_dict().items()}, torch.get_rng_state(), {}
    for n, b in norms.items():
        b.register_forward_hook(lambda mod, i, o, n=n: seen.__setitem__(n, o.detach()))
    with train.settled_batchnorm(m, px, act, starts, 40):
        assert not any(x.training for x in m.modules())
        r = torch.from_numpy(starts[:, None] + np.arange(5))
        with torch.no_grad():
            m.predict(m.encode(px[r].flatten(0, 1)).view(*r.shape, -1)[:, :4], m.embed_actions(act[r[:, :4]]))
        for o in seen.values():     # what follows a good BatchNorm has mean 0 and variance 1 over the training data
            assert o.mean(0).abs().max() < 0.15 and (o.var(0) - 1).abs().max() < 0.2
    assert m.training and all(x.training for x in m.modules()) and all(b.momentum == 0.1 for b in norms.values())
    assert all(torch.equal(v, before[k]) for k, v in m.state_dict().items()) and torch.equal(rng, torch.get_rng_state())


def test_first_losses_match_lewm():
    """The trainer's first loss equals LeWM's own forward (train.py, lejepa_forward) written out with the vendored classes."""
    cfg = io.load_config(REPO / "configs" / "base.toml", ["model.enc_layers=2", "model.pred_layers=2"])
    torch.manual_seed(0)
    m = build_model(cfg).train()
    x, a = torch.randint(0, 256, (4, 5, 64, 64, 3), dtype=torch.uint8), torch.randint(0, 18, (4, 5))
    torch.manual_seed(7)
    ours = m.losses(x, a)
    torch.manual_seed(7)
    mean, std = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
    batch = {"pixels": ((x / 255 - mean) / std).permute(0, 1, 4, 2, 3), "action": torch.eye(18)[a]}
    out = m.jepa.encode(batch)
    emb, act_emb = out["emb"], out["act_emb"]
    pred = (m.jepa.predict(emb[:, :4], act_emb[:, :4]) - emb[:, 1:]).pow(2).mean()
    torch.testing.assert_close(ours["pred"], pred, rtol=1e-5, atol=0)
    torch.testing.assert_close(ours["sigreg"], m.sigreg(emb.transpose(0, 1)), rtol=1e-5, atol=0)


def test_the_loss_uses_the_action_that_made_each_frame():
    torch.manual_seed(0)
    m = build_model(io.load_config(TINY)).eval()
    for b in m.jepa.predictor.transformer.layers:       # AdaLN starts at zero, which hides the actions
        torch.nn.init.normal_(b.adaLN_modulation[-1].weight, std=0.5)
    x, a = torch.randint(0, 256, (4, 5, 64, 64, 3), dtype=torch.uint8), torch.randint(0, C.N_ACTIONS, (4, 5))
    base, changed = m.losses(x, a)["pred"], []
    for t in range(5):
        b = a.clone()
        b[:, t] = (b[:, t] + 5) % C.N_ACTIONS
        changed.append(m.losses(x, b)["pred"].item() != base.item())
    assert changed == [True] * 4 + [False]              # actions[4] comes after the last frame


@pytest.mark.slow
def test_a_tiny_model_learns(workdir, monkeypatch):
    """One big box that moves 6 px per step as its actions say. In 300 steps the latent must come to hold its position, and the
    predictor must beat "nothing changes", which it can only do by using the right actions."""
    rng, L, E = np.random.default_rng(0), 30, 120
    a = np.stack([synthetic.random_actions(L, rng) for _ in range(E)])
    p = np.empty((E, L, 2))
    p[:, 0] = rng.uniform(9, 55, (E, 2))
    for t in range(1, L):
        p[:, t] = np.clip(p[:, t - 1] + 6 * np.array(synthetic._DIRS)[a[:, t - 1]], 9, 55)
    p = p.reshape(-1, 2)
    px = np.full((E * L, 64, 64, 3), synthetic.BG, np.uint8)
    for f, (x, y) in zip(px, p.round().astype(int)):
        f[y - 9:y + 9, x - 9:x + 9] = synthetic.WHITE
    still = np.zeros((E * L, 2))
    labels = np.concatenate([p, still, np.tile(np.arange(L), E)[:, None], still, p, still], 1)
    split, policy = np.arange(E) % 4 == 3, np.arange(E) // 4 % 2
    io.write_dataset(paths.dataset(), px, a.ravel(), np.zeros((E * L, 128)), labels, [L] * E, split, policy, range(E))

    big = model.ARPredictor     # LeWM's predictor and SIGReg are most of the cost here, and not what is tested
    monkeypatch.setattr(model, "ARPredictor", lambda **k: big(**k | {"heads": 4, "mlp_dim": 256}))
    monkeypatch.setattr(model, "SIGReg", lambda **k: SIGReg(**k | {"num_proj": 128}))
    assert train.main(["--config", TINY, "--run", "a", "--set", "train.steps=300", "train.batch=32", "train.lr=6e-4",
                       "train.sigreg_weight=0.1", "model.dropout=0.0", "log.probe_every=50", "log.every=50"]) == 0
    r = pd.read_csv(paths.run_dir("a") / "probes.csv")
    err, ratio = r.agent_player_rmse_px, r.val_pred_over_copy
    assert err[0] > 10 and err.iloc[-1] < 4 and ratio[0] > 1.5 and ratio.iloc[-1] < 0.8
    assert (ratio[1:] < 1.5).all()    # with BatchNorm's running statistics it was above 10 half-way

    m, d = load_model(paths.checkpoint("a", 300)), io.read_dataset()
    w = d.windows(5, C.VAL)[:, None] + np.arange(5)
    with torch.no_grad():
        z = m.encode(torch.from_numpy(d.pixels[w.ravel()])).view(*w.shape, -1)
        loss = lambda rows: (m.predict(z[:, :4], m.embed_actions(torch.from_numpy(d.action[rows[:, :4]]))) - z[:, 1:]).pow(2).mean().item()
        assert loss(w) < 0.7 * loss(rng.permutation(w))


def test_configs_load():
    sweep, final = (io.load_config(REPO / "configs" / f"{n}.toml") for n in ("sweep", "final"))
    for c in (sweep, final):
        train.check_config(c)
        assert c["train"]["batch"] == 128 and c["train"]["amp"] == "bf16" and c["model"]["enc_layers"] == 12
    assert [round(k * final["train"]["steps"]) for k in final["log"]["keep"]] == [15000, 30000, 45000, 60000]
    with pytest.raises(SystemExit, match="amp"):
        train.check_config(final | {"train": final["train"] | {"amp": "fp16"}})
