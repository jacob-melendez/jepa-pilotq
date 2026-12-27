"""Probes, decoder and rollouts: alignment, leakage, the known-answer control and resuming."""
import os
import signal
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from jepa_pilot import constants as C
from jepa_pilot import decoder, io, paths, probes, rollout, synthetic
from jepa_pilot.decoder import Decoder
from jepa_pilot.linear import LinearProbe
from jepa_pilot.model import build_model, encode_frames, load_model, save_checkpoint

RUN, STEP, T, N = "final_s0", 40, 24, 3
SMALL = (32, 32, 16, 16, 8)      # decoder widths
CONFIG = Path(__file__).parents[1] / "configs" / "tiny.toml"


def tiny_model(seed=0):
    """Untrained, but with the action path switched on: AdaLN starts at zero, which would make the predictor ignore actions."""
    torch.manual_seed(seed)
    m = build_model(io.load_config(CONFIG)).eval()
    for b in m.jepa.predictor.transformer.layers:
        torch.nn.init.normal_(b.adaLN_modulation[-1].weight, std=0.5)
    return m


def random_decoder(gain=1.0):
    """Untrained and exaggerated, so that small changes of the latent show up in uint8 frames."""
    torch.manual_seed(1)
    dec = Decoder(SMALL).eval().requires_grad_(False)
    dec.median += 0.5
    dec.out.weight *= gain
    return dec


@pytest.fixture
def ready(workdir, monkeypatch):
    """A checkpoint with probe and decoder, small P20/R20 sets, a baseline and a committed selection."""
    save_checkpoint(paths.checkpoint(RUN, STEP), tiny_model(), STEP)
    monkeypatch.setattr(C, "N_DIAMOND_RUNS", 3)
    rng, ev = np.random.default_rng(0), paths.eval_dir(RUN, STEP)
    LinearProbe(rng.normal(size=(C.EMBED, 4)), np.arange(4.0)).save(ev / "probe.npz")
    random_decoder(3.0).save(ev / "decoder.pt")
    runs = [f"r{k}" for k in range(C.N_DIAMOND_RUNS)]
    synthetic.make_eval_set("P20", n=N, T=T, runs=("orig", *runs))
    synthetic.make_baseline(paths.baseline(), n_starts=3, T=T)
    io.write_json(paths.results() / "selection.json", {"step": STEP, "runs": [RUN], "table": []})
    return paths.run_label(RUN, STEP)


def roll(*extra, sets=("P20",)):
    return rollout.main(["--run", RUN, "--step", str(STEP), "--set", *sets, "--sequences", str(N), *extra])


def arms(label, arm):
    return io.load_rollouts("P20", arm, label, expect=N)


# ------------------------------------------------------------------------------------------------ the rollout command
def test_changing_an_action_first_changes_the_next_frame(ready):
    assert roll() == 0
    before = {a: arms(ready, a)[1] for a in rollout.LATENT_ARMS}
    r = io.load_rollouts("P20", "real", "real")[1]
    diamond = [io.load_rollout(paths.rollout_file("P20", "diamond", k, r.seed)) for k in io.list_runs("P20", "diamond")]
    for t in (3, 11):       # 3 is the last context step, whose action makes the first predicted frame
        actions = r.actions.copy()
        actions[t] = (actions[t] + 5) % C.N_ACTIONS
        for q in (r, *diamond):       # they must share the actions, or the command refuses
            io.save_rollout("P20", replace(q, actions=actions))
        assert roll("--force") == 0
        for a in rollout.LATENT_ARMS:
            new, old = arms(ready, a)[1], before[a]
            for x, y in ((new.frames, old.frames), (new.positions, old.positions), (new.latents, old.latents)):
                diff = np.array([not np.array_equal(p, q) for p, q in zip(x, y)])
                assert not diff[:t + 1].any() and diff[t + 1], (a, t, diff)


def test_arms_hold_what_the_interface_says(ready):
    assert roll() == 0
    model, dec = load_model(paths.checkpoint(RUN, STEP)), Decoder.load(paths.eval_dir(RUN, STEP) / "decoder.pt")
    probe = LinearProbe.load(paths.eval_dir(RUN, STEP) / "probe.npz")
    real = io.load_rollouts("P20", "real", "real")
    got = {a: arms(ready, a) for a in ("jepa_real", *rollout.LATENT_ARMS)}
    for k, r in enumerate(real):
        zr = encode_frames(model, r.frames)
        back = encode_frames(model, dec.decode(zr[:C.CTX]))
        for a, rs in got.items():
            q = rs[k]
            assert q.seed == r.seed and np.array_equal(q.actions, r.actions) and q.policy == r.policy
            np.testing.assert_allclose(q.positions[:, 1, 0], probe(q.latents)[:, 2], rtol=1e-5)      # opponent x is the third probe output
            assert np.array_equal(q.frames, dec.decode(q.latents))
        np.testing.assert_allclose(got["jepa_real"][k].latents, zr, atol=1e-4)
        np.testing.assert_allclose(got["jepa_latent"][k].latents[:C.CTX], zr[:C.CTX], atol=1e-4)
        for a in ("jepa_pixel", "jepa_oncetrip"):
            np.testing.assert_allclose(got[a][k].latents[:C.CTX], back, atol=1e-3)
        noise = got["jepa_noise"][k].latents[:C.CTX] - zr[:C.CTX]
        np.testing.assert_allclose(np.linalg.norm(noise, axis=1), np.linalg.norm(back - zr[:C.CTX], axis=1), rtol=1e-3)
        # same context, so the first prediction agrees; feeding pixels back can only show from the next step on
        a, b = got["jepa_pixel"][k].latents, got["jepa_oncetrip"][k].latents
        np.testing.assert_allclose(a[C.CTX], b[C.CTX], atol=1e-3)
        assert np.abs(a[C.CTX + 1] - b[C.CTX + 1]).max() > 1e-2
        # rulers
        q = io.load_rollouts("P20", "diamond_ruler", f"{ready}+r2")[k]
        g = io.load_rollouts("P20", "diamond", "r2")[k]
        assert np.array_equal(q.frames, dec.decode(encode_frames(model, g.frames)))
        np.testing.assert_array_equal(q.positions, io.track_positions(q.frames))
        frozen = io.load_rollouts("P20", "ruler_frozen", ready)[k].frames
        same = lambda x, y: np.abs(x.astype(int) - y).max() <= 1      # a batch of another size may round differently
        assert same(frozen[0], dec.decode(zr[3:4])[0]) and not same(frozen[0], dec.decode(zr[2:3])[0]) and (frozen == frozen[:1]).all()
        mean = np.load(paths.baseline())["mean_frame"][C.AGENT]
        assert same(io.load_rollouts("P20", "ruler_average", ready)[k].frames[-1], dec.decode(encode_frames(model, mean[None]))[0])


def test_results_do_not_depend_on_the_batch(ready):
    """Finished files are skipped, so deleting one sequence makes the command compute it alone."""
    assert roll() == 0
    before = {a: arms(ready, a) for a in rollout.LATENT_ARMS}
    files = {a: [paths.rollout_file("P20", a, ready, r.seed) for r in before[a]] for a in before}
    stamps = {f: f.stat().st_mtime_ns for fs in files.values() for f in fs}
    for fs in files.values():
        fs[1].unlink()
    assert roll() == 0
    for a, fs in files.items():
        np.testing.assert_allclose(io.load_rollout(fs[1]).latents, before[a][1].latents, atol=2e-3)
        assert all(f.stat().st_mtime_ns == stamps[f] for f in (fs[0], fs[2]))


def test_the_test_sets_wait_for_the_selection(ready):
    f = paths.results() / "selection.json"
    refused = lambda: not (paths.work() / "rollouts" / "P20" / "jepa_real").exists()
    for sel in (None, {"step": STEP + 1, "runs": [RUN]}, {"step": STEP, "runs": ["final_s1"]}):
        f.unlink(missing_ok=True)
        if sel:
            io.write_json(f, sel)
        with pytest.raises(SystemExit, match="refus"):
            roll()
        assert refused()
    with pytest.raises(SystemExit):
        rollout.main(["--run", RUN, "--set", "P20"])     # no --step
    assert refused()


def test_missing_diamond_runs_are_reported_after_the_jepa_work_is_saved(ready):
    paths.rollout_file("P20", "diamond", "r1", 1001).unlink()
    with pytest.raises(SystemExit, match="r1"):
        roll()
    assert len(arms(ready, "jepa_noise")) == N and len(io.list_runs("P20", "diamond_ruler")) == C.N_DIAMOND_RUNS


def test_a_signal_stops_between_arms_and_the_next_call_finishes(ready, monkeypatch):
    answers = iter([False, True])
    with monkeypatch.context() as m:
        m.setattr(rollout, "catch_signals", lambda: lambda: next(answers))
        assert roll() == 85
    assert len(arms(ready, "jepa_real")) == N and not io.list_runs("P20", "jepa_latent")
    assert roll() == 0 and len(arms(ready, "jepa_noise")) == N


# ------------------------------------------------------------------------------------------------ the control and the noise
def test_a_perfect_decoder_leaves_nothing_between_the_arms():
    """Known answer: if E(D(z)) = z, all four rollouts are the same and the matched noise is zero."""
    m, dirs = tiny_model(), torch.randn(2, 16, C.EMBED)
    z, a = torch.randn(2, C.CTX, C.EMBED), torch.randint(0, C.N_ACTIONS, (2, 16))
    base = rollout.run_arm("jepa_latent", m, z, a)
    for arm in rollout.LATENT_ARMS[1:]:
        assert torch.equal(rollout.run_arm(arm, m, z, a, lambda x: x, dirs), base), arm


def test_oncetrip_is_the_plain_rollout_from_another_context():
    m, trip, calls = tiny_model(), lambda x: 0.8 * x + 0.1, []
    z, a = torch.randn(2, C.CTX, C.EMBED), torch.randint(0, C.N_ACTIONS, (2, 12))
    once = rollout.run_arm("jepa_oncetrip", m, z, a, lambda x: calls.append(1) or trip(x))
    assert len(calls) == C.CTX
    torch.testing.assert_close(once, rollout.run_arm("jepa_latent", m, trip(z), a))


def test_noise_is_as_long_as_the_round_trip_error_at_every_step():
    m, T_ = tiny_model(), 12
    trip = lambda x: x + 0.3 * torch.sin(5 * x)
    dirs = torch.randn(2, T_, C.EMBED) * torch.linspace(0, 1, C.EMBED)
    z, a = torch.randn(2, C.CTX, C.EMBED), torch.randint(0, C.N_ACTIONS, (2, T_))
    out = rollout.run_arm("jepa_noise", m, z, a, trip, dirs)
    # Rebuild what the model was shown and check that it explains the next prediction
    seen = [out[:, t] for t in range(C.CTX)]
    for t in range(C.CTX, T_):
        torch.testing.assert_close(m.predict(torch.stack(seen[-C.CTX:], 1), m.embed_actions(a)[:, t - C.CTX:t])[:, -1], out[:, t], atol=1e-4, rtol=1e-4)
        shown = rollout.matched_noise(out[:, t], trip, dirs[:, t])
        torch.testing.assert_close((shown - out[:, t]).norm(dim=1), (trip(out[:, t]) - out[:, t]).norm(dim=1), atol=1e-4, rtol=1e-4)
        seen.append(shown)
    torch.testing.assert_close((out[:, 0] - z[:, 0]).norm(dim=1), (trip(z[:, 0]) - z[:, 0]).norm(dim=1), atol=1e-4, rtol=1e-4)


def test_noise_comes_from_another_sequence_and_is_as_persistent_as_a_round_trip_error(ready):
    """The arm's directions are the next sequence's real round-trip errors at the same step."""
    assert roll() == 0
    model, dec = load_model(paths.checkpoint(RUN, STEP)), Decoder.load(paths.eval_dir(RUN, STEP) / "decoder.pt")
    z = [r.latents for r in arms(ready, "jepa_real")]
    errors = [encode_frames(model, dec.decode(x)) - x for x in z]
    got = arms(ready, "jepa_noise")
    for k in range(N):
        d, donor = got[k].latents[:C.CTX] - z[k][:C.CTX], errors[(k + 1) % N][:C.CTX]
        cos = (d * donor).sum(1) / np.linalg.norm(d, axis=1) / np.linalg.norm(donor, axis=1)
        np.testing.assert_allclose(cos, 1, atol=1e-3)
    with pytest.raises(SystemExit, match="two sequences"):
        rollout.donor_errors(errors[:1])


def test_a_new_probe_or_decoder_never_keeps_old_rollouts(ready, monkeypatch):
    synthetic.make_dataset(paths.dataset(), n_train=3, n_val=1, ep_len=70)
    monkeypatch.setattr(decoder, "BATCH", 8)
    monkeypatch.setattr(decoder, "WIDTH", SMALL)
    dec = ["--run", RUN, "--step", str(STEP), "--train-steps", "2", "--force"]
    assert rollout.main(["--run", RUN, "--set", "VAL"]) == 0 and io.list_runs("VAL", "jepa_latent") == [ready]
    assert probes.main(["--run", RUN, "--force"]) == 0 and io.list_runs("VAL", "jepa_latent") == []
    assert decoder.main(dec) == 0 and roll() == 0
    for cmd, args in ((probes, ["--run", RUN, "--force"]), (decoder, dec)):       # the test sets are never scored again by accident
        with pytest.raises(SystemExit, match="already scored"):
            cmd.main(args)
    assert (paths.eval_dir(RUN, STEP) / "decoder.pt").exists() and (paths.eval_dir(RUN, STEP) / "probe.npz").exists()


# ------------------------------------------------------------------------------------------------ probes and VAL
def test_probe_uses_training_frames_only(workdir):
    synthetic.make_dataset(paths.dataset(), n_train=3, n_val=1, ep_len=70)
    save_checkpoint(paths.checkpoint(RUN, STEP), tiny_model(), STEP)
    ev = paths.eval_dir(RUN, STEP)
    assert probes.main(["--run", RUN]) == 0      # no --step: finds the kept checkpoint
    W, mlp, js = dict(np.load(ev / "probe.npz")), torch.load(ev / "probe_mlp.pt"), io.read_json(ev / "probes.json")
    assert W["W"].shape == (C.EMBED, 4) and set(js["gate"]["linear"]) == {"player_err_le_1.5px", "player_r2_ge_0.8", "pass"}
    import h5py
    d = io.read_dataset()
    with h5py.File(paths.dataset(), "r+") as f:
        v = d.frames(C.VAL)
        f["labels"][v] = np.random.default_rng(0).uniform(0, 64, (len(v), len(C.LABELS)))
        f["pixels"][v] = np.zeros((len(v), 64, 64, 3), np.uint8)
    assert probes.main(["--run", RUN, "--force"]) == 0
    assert np.array_equal(np.load(ev / "probe.npz")["W"], W["W"])
    assert all(torch.equal(v, mlp[k]) for k, v in torch.load(ev / "probe_mlp.pt").items())
    assert io.read_json(ev / "probes.json")["agent"] != js["agent"]
    # and it does react to training labels
    with h5py.File(paths.dataset(), "r+") as f:
        f["labels"][d.frames(C.TRAIN)] = f["labels"][d.frames(C.TRAIN)] + 1
    assert probes.main(["--run", RUN, "--force"]) == 0
    np.testing.assert_allclose(np.load(ev / "probe.npz")["b"], W["b"] + 1, atol=1e-2)


def test_position_probe_keeps_the_order_and_handles_a_missing_opponent():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(3000, C.EMBED)).astype(np.float32)
    y = (Z[:, :4] * [1, 2, 3, 4] + [10, 20, 30, 40]).astype(np.float32)
    y[:2500, 2:] = np.nan       # the player's fit must still use all rows
    p = probes.fit_position_probe(Z, y)
    pos = rollout.positions_from(p, Z[-100:])
    np.testing.assert_allclose(pos[:, 0], Z[-100:, :2] * [1, 2] + [10, 20], atol=0.02)
    np.testing.assert_allclose(pos[:, 1], Z[-100:, 2:4] * [3, 4] + [30, 40], atol=0.02)


def test_mlp_probe_learns_a_curve_and_holds_out_whole_training_episodes(workdir):
    rng = np.random.default_rng(0)
    h = rng.uniform(-1, 1, (6000, 4))
    Z = (h @ rng.normal(size=(4, C.EMBED))).astype(np.float32)
    y = (30 + 5 * h ** 2).astype(np.float32)         # a linear probe gets R2 = 0 here
    y[::7, 2] = np.nan
    p = probes.fit_mlp_probe(Z, y, np.arange(6000) >= 5000, "cpu", epochs=25)
    assert np.nanmean((p.predict(Z[5000:]) - y[5000:]) ** 2) < 0.1 * np.nanvar(y)
    synthetic.make_dataset(paths.dataset(), n_train=3, n_val=1, ep_len=20)
    d = io.read_dataset()
    held = probes.hold_out_episodes(d).reshape(-1, 20)
    assert len(held) == 6 and (held.all(1) | ~held.any(1)).all() and held[:3].all(1).sum() == held[3:].all(1).sum() == 1


def test_val_pieces_line_up_with_the_dataset(workdir):
    synthetic.make_dataset(paths.dataset(), n_train=1, n_val=2, ep_len=130)
    save_checkpoint(paths.checkpoint(RUN, STEP), tiny_model(), STEP)
    with pytest.raises(SystemExit, match="jepa_pilot.probes"):
        rollout.main(["--run", RUN, "--set", "VAL"])
    LinearProbe(np.eye(C.EMBED)[:, :4], np.zeros(4)).save(paths.eval_dir(RUN, STEP) / "probe.npz")
    assert rollout.main(["--run", RUN, "--set", "VAL"]) == 0       # no selection needed
    d, model = io.read_dataset(), load_model(paths.checkpoint(RUN, STEP))
    real, pred = io.load_rollouts("VAL", "real", "real", expect=8), io.load_rollouts("VAL", "jepa_latent", paths.run_label(RUN, STEP), expect=8)
    assert {r.t0 for r in real} == {0, 64} and {r.policy for r in real} == {0, 1}
    for r, p in zip(real, pred):
        e = np.flatnonzero(d.ep_seed == r.seed)[0]
        assert d.ep_split[e] == C.VAL and (p.seed, p.t0) == (r.seed, r.t0) and p.frames is None
        i = d.ep_offset[e] + r.t0
        np.testing.assert_array_equal(r.positions, io.track_positions(d.pixels[i:i + 64]))
        assert np.array_equal(r.actions, d.action[i:i + 64]) and np.array_equal(p.actions, r.actions)
        z = model.rollout(torch.as_tensor(encode_frames(model, d.pixels[i:i + 4]))[None], torch.as_tensor(r.actions)[None])[0].numpy()
        np.testing.assert_allclose(p.latents, z, atol=2e-3)
        np.testing.assert_allclose(p.positions.reshape(64, 4), p.latents[:, :4], atol=1e-5)


# ------------------------------------------------------------------------------------------------ decoder
def test_band_power_sees_a_uniform_fade_and_a_blur():
    from scipy.ndimage import uniform_filter
    f = synthetic.render(synthetic.simulate(synthetic.random_actions(6, np.random.default_rng(0)), np.random.default_rng(0)))
    half = ((f.astype(float) - synthetic.BG) / 2 + synthetic.BG).round().astype(np.uint8)
    blur = uniform_filter(f.astype(float), (0, 5, 5, 0)).round().astype(np.uint8)
    med = np.full((64, 64, 3), synthetic.BG, np.uint8)
    med[0, 0] = 0
    assert all(abs(v - 0.25) < 0.02 for v in decoder.compare(f, half, med)["power_ratio"].values())
    r = decoder.compare(f, blur, med)["power_ratio"]
    assert r["high"] < 0.25 < r["low"]


def test_a_background_with_noise_is_not_a_good_decoder():
    rng = np.random.default_rng(0)
    f, other = (synthetic.render(synthetic.simulate(synthetic.random_actions(40, rng), rng)) for _ in range(2))
    med = np.random.default_rng(1).integers(0, 256, (64, 64, 3)).astype(np.uint8)      # a busy background, as the ring and crowd are
    boxers = lambda x: np.where((x != np.array(synthetic.BG)).any(-1, keepdims=True), x, med).astype(np.uint8)
    noisy = lambda x: (x + rng.normal(0, 12, x.shape)).clip(0, 255).round().astype(np.uint8)
    corr = lambda d: decoder.compare(boxers(f), d, med)["correlation"]["high"]
    assert corr(noisy(np.repeat(med[None], 40, 0))) < 0.1 and corr(boxers(other)) < C.MIN_HIGH_CORR < corr(noisy(boxers(f)))
    assert corr(np.repeat(med[None], 40, 0)) is None


def test_interrupted_decoder_training_equals_uninterrupted(tmp_path, monkeypatch):
    monkeypatch.setattr(decoder, "BATCH", 8)
    monkeypatch.setattr(decoder, "WIDTH", SMALL)
    rng = np.random.default_rng(0)
    x, Z = synthetic.render(synthetic.simulate(synthetic.random_actions(50, rng), rng)), rng.normal(size=(50, C.EMBED)).astype(np.float32)
    whole = decoder.train(x, Z, tmp_path / "a.pt", 8, lambda: False, "cpu")
    asked = iter([False] * 5 + [True])
    assert decoder.train(x, Z, tmp_path / "b.pt", 8, lambda: next(asked), "cpu") is None
    assert torch.load(tmp_path / "b.pt")["step"] == 5
    rest = decoder.train(x, Z, tmp_path / "b.pt", 8, lambda: False, "cpu")
    for k, v in whole.state_dict().items():
        assert torch.equal(v, rest.state_dict()[k]), k


def test_decoder_command_saves_on_a_signal_and_finishes_later(workdir, monkeypatch):
    synthetic.make_dataset(paths.dataset(), n_train=1, n_val=1, ep_len=30)
    save_checkpoint(paths.checkpoint(RUN, STEP), tiny_model(), STEP)
    monkeypatch.setattr(decoder, "BATCH", 8)
    monkeypatch.setattr(decoder, "WIDTH", SMALL)
    args, ev = ["--run", RUN, "--step", str(STEP), "--train-steps", "4"], paths.eval_dir(RUN, STEP)
    encode = decoder.encode_frames
    with monkeypatch.context() as m:       # the signal arrives while the training frames are being encoded
        m.setattr(decoder, "encode_frames", lambda *a: os.kill(os.getpid(), signal.SIGUSR1) or encode(*a))
        assert decoder.main(args) == 85
    assert (ev / "decoder_last.pt").exists() and not (ev / "decoder.pt").exists()
    assert decoder.main(args) == 0 and not (ev / "decoder_last.pt").exists()
    js, dec = io.read_json(ev / "decoder.json"), Decoder.load(ev / "decoder.pt")
    assert set(js["agent"]["power_ratio"]) == {"low", "mid", "high"} and js["agent"]["n"] == 30
    out = dec.decode(np.zeros((3, C.EMBED)))
    assert out.shape == (3, 64, 64, 3) and out.dtype == np.uint8
    stamp = (ev / "decoder.pt").stat().st_mtime_ns
    assert decoder.main(args) == 0 and (ev / "decoder.pt").stat().st_mtime_ns == stamp


@pytest.mark.slow
def test_decoder_keeps_the_boxers_and_the_high_band(tmp_path, monkeypatch):
    """Latents that hold the positions exactly: the decoder must draw both boxers in the right place, with their sharp edges."""
    monkeypatch.setattr(decoder, "BATCH", 16)
    monkeypatch.setattr(decoder, "WIDTH", (64, 64, 32, 24, 16))
    rng = np.random.default_rng(0)
    pos = rng.uniform([[18, 24], [34, 40]], [[32, 24.4], [48, 40.4]], (1500, 2, 2))      # side to side, so that a minute is enough
    x = synthetic.render(pos)
    feats = np.concatenate([np.sin(pos.reshape(-1, 4) * w + p) for w in (0.2, 0.5, 1, 2) for p in (0, 1.5)], 1)
    Z = (feats @ rng.normal(size=(feats.shape[1], C.EMBED))).astype(np.float32)
    dec = decoder.train(x[:1300], Z[:1300], tmp_path / "last.pt", 500, lambda: False, "cpu")
    r = decoder.compare(x[1300:], dec.decode(Z[1300:]), np.median(x, 0).astype(np.uint8))
    print(r)     # shown by pytest -s
    assert r["power_ratio_background_only"]["high"] < 0.05      # else the median frame would pass by itself
    assert r["player"]["median_px_err"] < 1 and r["player"]["miss_rate"] < 0.05 and r["power_ratio"]["high"] > 0.25
