import os
import signal
import subprocess
import sys
import time

import h5py
import numpy as np
import pytest

from jepa_pilot import constants as C
from jepa_pilot import data, diamond, io, p1, paths, synthetic


def run(module, *args, ok=True):
    r = subprocess.run([sys.executable, "-m", f"jepa_pilot.{module}", *map(str, args)], cwd=paths.REPO, capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stdout + r.stderr
    return r.stdout + r.stderr


# ------------------------------------------------------------------------------------------------ fast
def test_policies_and_splits_never_share_a_seed():
    used = [s for name in ("train", "val", "starts") for p in (C.AGENT, C.RANDOM) for s in data.policy_seeds(name, p)]
    assert len(set(used)) == len(used)
    assert not set(used) & {*C.SEEDS["P20"], *C.SEEDS["R20"], *C.RQ3_SEEDS}
    noise = [diamond.rollout_seed(s, r) for r in range(C.N_DIAMOND_RUNS) for k in ("P20", "R20") for s in C.SEEDS[k]]
    assert len(set(noise)) == len(noise) and not set(noise) & set(C.SEEDS["P20"])      # Project 1's noise seed is the environment seed


def test_labels_are_in_the_documented_columns():
    ram = np.random.default_rng(0).integers(0, 256, (7, 128), dtype=np.uint8)
    trk = np.arange(28, dtype=np.float32).reshape(7, 2, 2)      # [T, object, xy]
    lab = {n: c for n, c in zip(C.LABELS, data.make_labels(ram, trk).T)}
    for i, obj in enumerate(C.OBJECTS):
        for j, xy in enumerate("xy"):
            slope, offset = C.RAM_TO_PX[f"{obj}_{xy}"]
            np.testing.assert_allclose(lab[f"{obj}_{xy}"], slope * ram[:, C.RAM[f"{obj}_{xy}"]] + offset, rtol=1e-5)
            np.testing.assert_array_equal(lab[f"trk_{obj}_{xy}"], trk[:, i, j])
    ram[0, [16, 17, 18, 19]] = 0x1B, 0x59, 0x91, 0x07            # 1:59 left, 91 to 7; the low half of byte 16 is something else
    first = dict(zip(C.LABELS, data.make_labels(ram, trk)[0]))
    assert (first["clock"], first["player_score"], first["opponent_score"]) == (119, 91, 7)


def test_random_policy_is_held_and_starts_afresh():
    actions = lambda seed: [choose(t, None) for choose in [data.random_policy(seed)] for t in range(4000)]
    a = actions(5)
    np.testing.assert_array_equal(a, synthetic.random_actions(4000, np.random.default_rng(5)))
    assert a == actions(5) and a != actions(6)
    changes = np.count_nonzero(np.diff(a))
    assert abs(changes / 4000 - C.HOLD_P * 17 / 18) < 0.03 and set(a) == set(range(C.N_ACTIONS))


def slow_for_low_seeds(kind, seed):
    """Finishes out of order when several workers run."""
    time.sleep(0.2 if seed % 3 == 0 else 0)
    return 10 + seed % 7 if kind == "steps" else int(seed % 4 != 1)


def test_chosen_episodes_do_not_depend_on_the_number_of_workers():
    def go(workers):
        return data.gather([data.Stream("a", slow_for_low_seeds, ("steps",), range(100, 200), 60, 10, 10),
                            data.Stream("b", slow_for_low_seeds, ("survived",), range(200, 300), 4, 1, 10)], workers, "test")
    one = go(1)
    assert one == go(3)
    a, b = one
    values = [slow_for_low_seeds("steps", s) for s in a]
    assert a == list(range(100, 100 + len(a))) and sum(values) >= 60 > sum(values[:-1])
    assert b == [200, 201, 202, 203, 204]       # 201 gives nothing, so a fifth seed is needed
    with pytest.raises(RuntimeError, match="all 3 seeds"):
        data.gather([data.Stream("c", slow_for_low_seeds, ("steps",), range(3), 60, 10, 10)], 2, "test")


def test_summary_numbers():
    n = 100
    trk = np.random.default_rng(0).uniform(20, 40, (2 * n, 2, 2)).astype(np.float32)
    lab = data.make_labels(np.zeros((2 * n, 128), np.uint8), trk)
    lab[:, :4] = trk.reshape(-1, 4)
    lab[n:, 0] += 3; lab[n:, 1] += 4                                     # the player's RAM position is 5 px off under random play
    lab[n:n + 10, C.TRK_COLUMNS[2:]] = np.nan                           # and the opponent is missed in 10 of 100 frames
    s = data.summarise(lab, np.array([60, 40, 100]), np.array([0, 1, 0]), np.array([0, 0, 1]), np.array([10000, 20000, 15000]), np.array([1., 2., -3.]))
    a, r = s["policies"]["agent"], s["policies"]["random"]
    assert a["train"]["seeds"] == [10000] and a["val"]["steps"] == 40 and a["val"]["mean_return"] == 2 and r["train"]["mean_return"] == -3
    assert a["ram_vs_tracker_px"]["player"]["p95"] == 0 and a["tracker_miss_rate"]["opponent"] == 0
    assert abs(r["ram_vs_tracker_px"]["player"]["median"] - 5) < 1e-3 and r["ram_vs_tracker_px"]["opponent"]["median"] == 0
    assert r["tracker_miss_rate"] == {"player": 0.0, "opponent": 0.1}
    np.testing.assert_allclose(a["player_std_px_xy"], trk[:n, 0].std(0), rtol=1e-4)


def test_sheet_geometry(tmp_path):
    """Every tile must land at its own step, real on the left and generated on the right."""
    from PIL import Image
    rng = np.random.default_rng(0)
    real, gen = rng.integers(0, 256, (2, C.T_EVAL, 64, 64, 3), dtype=np.uint8)
    a = np.zeros((25 * 64, 20 * 132, 3), np.uint8)
    for t in range(C.T_EVAL):
        r, c = divmod(t, 20)
        a[r * 64:r * 64 + 64, c * 132:c * 132 + 64], a[r * 64:r * 64 + 64, c * 132 + 68:c * 132 + 132] = real[t], gen[t]
    Image.fromarray(a).save(tmp_path / "s.png", compress_level=0)
    got = p1.read_sheet(tmp_path / "s.png")
    assert np.array_equal(got[0], real) and np.array_equal(got[1], gen)


def test_missing_values_must_agree():
    x = np.array([1., np.nan, 3.])
    assert p1.max_difference(x, x + 0.5) == 0.5 and p1.max_difference(x, np.array([1., 2., 3.])) == np.inf


def test_outputs_of_another_size_are_refused_not_skipped(workdir):
    synthetic.make_baseline(paths.baseline(), n_starts=5, T=30)
    data.starts(1, 5, 30, False)                                        # same size: skipped without playing anything
    with pytest.raises(SystemExit, match="--force"):
        data.starts(1, 200, 500, False)
    synthetic.make_dataset(paths.dataset(), n_train=2, n_val=1, ep_len=30)
    io.write_json(paths.results() / "dataset.json", {})
    data.collect(1, 60, 60, 1, False)
    with pytest.raises(SystemExit, match="--force"):
        data.collect(1, 75000, 25000, 10, False)
    synthetic.make_eval_set("P20", n=1, T=30, runs=("r0",))
    assert diamond.is_done("P20", 1000, 0, 30) and not diamond.is_done("P20", 1000, 1, 30)
    with pytest.raises(SystemExit, match="--force"):
        diamond.is_done("P20", 1000, 0, 500)


# ------------------------------------------------------------------------------------------------ slow: emulator and DIAMOND's weights
@pytest.mark.slow
def test_agent_loop_equals_project_1():
    from spectral_forensics.diamond_io import collect_one
    seed, T = 10003, 200
    frames, actions = collect_one(C.GAME, T, seed, C.EPSILON)
    data.play(seed + 1, data.agent_policy(seed + 1), 20)                 # an earlier episode must leave nothing behind
    e = data.play(seed, data.agent_policy(seed), T)
    np.testing.assert_array_equal(e.actions, actions)
    np.testing.assert_array_equal(e.frames, frames)
    assert not e.ended and e.ram.shape == (T, 128)
    again = data.play(seed, lambda t, _: actions[t], T)                  # stored actions rebuild frames and RAM
    assert np.array_equal(again.frames, frames) and np.array_equal(again.ram, e.ram)


@pytest.mark.slow
def test_ram_belongs_to_its_frame_and_episode_runs_to_the_end():
    e = data.play(15000, data.random_policy(15000))
    assert e.ended and 1700 < len(e.frames) < 1800
    lab = data.make_labels(e.ram, io.track_positions(e.frames))
    ram, trk = lab[:, :2], lab[:, C.TRK_COLUMNS[:2]]
    # Compare movements, which ignores any constant offset between the two: a shift by one step in either direction must fit worse.
    d_ram, d_trk = np.diff(ram, axis=0), np.diff(trk, axis=0)
    err = {k: np.abs(d_ram[5 + k:len(d_ram) - 5 + k] - d_trk[5:-5]).mean() for k in (-1, 0, 1)}
    assert err[0] < 0.7 * min(err[-1], err[1]), err
    # The clock byte counts down, so the terminal (stale) frame was not kept
    assert int(e.ram[-1, C.RAM["clock"]]) in (0, 1)


@pytest.mark.slow
def test_p1_accepts_the_original_and_catches_small_errors(workdir):
    import pandas as pd
    seeds, actions = p1.load_actions()
    report, (real, gen) = p1.recover(0, seeds[0], actions[0])
    assert report["ok"] and real.frames.shape == (500, 64, 64, 3) and not np.array_equal(real.frames, gen.frames)
    tables = [pd.read_csv(paths.p1_root() / "results" / f"{t}_Boxing.csv") for t in ("metrics", "object_tracks")]

    def check(real_f=real.frames, gen_f=gen.frames, pr=real.positions, pg=gen.positions, a=actions[0]):
        return p1.check_sequence(real_f, gen_f, pr, pg, 0, seeds[0], a, *tables)
    late = check(a=np.roll(actions[0], 1))
    assert not late["replay_exact"] and not late["ok"]
    assert not check(gen_f=np.roll(gen.frames, 1, 0))["ok"]              # generated frames one step late
    assert check(pr=real.positions[:, ::-1])["tracks_max_err_px"] > 1    # objects swapped
    one = real.frames.copy()
    one[250, 30, 30, 0] ^= 1                                            # a single bit in a single pixel
    assert check(real_f=one)["replay_first_wrong_frame"] == 250


@pytest.mark.slow
def test_collect_is_complete_and_reproducible(workdir, monkeypatch):
    size = ("--agent-steps", 500, "--random-steps", 2000, "--val-episodes", 1)
    run("data", "collect", "--workers", 2, *size)
    d, info = io.read_dataset(), io.read_json(paths.results() / "dataset.json")
    assert d.ep_seed.tolist() == [10000, 15000, 15001, 20000, 25000] and d.ep_split.tolist() == [0, 0, 0, 1, 1]
    assert d.ep_policy.tolist() == [0, 1, 1, 0, 1]
    assert [d.ep_len[d.episodes(C.TRAIN, p)].sum() for p in (0, 1)] == [500, 2000]
    assert d.ep_len[1] > 1700 and (d.ep_len[d.episodes(C.VAL)] > 500).all()            # whole episodes, except the last training one
    assert info["policies"]["random"]["val"]["seeds"] == [25000]
    for i in range(len(d.ep_len)):                                                      # rows really belong to their seed and to each other
        s = slice(d.ep_offset[i], d.ep_offset[i] + d.ep_len[i])
        e = data.play(int(d.ep_seed[i]), lambda t, _: d.action[s][t], int(d.ep_len[i]))
        assert np.array_equal(e.frames, d.pixels[s]) and np.array_equal(e.ram, d.ram[s])
    np.testing.assert_allclose(io.track_positions(d.pixels[:50]).reshape(-1, 4), d.labels[:50, C.TRK_COLUMNS])
    assert not data.shard_path(0, 0).parent.exists() and "skip" in run("data", "collect", *size)
    first = paths.dataset()
    monkeypatch.setenv("JEPA_WORK", str(workdir / "other"))
    run("data", "collect", "--workers", 1, *size)
    with h5py.File(first) as a, h5py.File(paths.dataset()) as b:
        assert set(a) == set(b) and all(np.array_equal(a[k][:], b[k][:], equal_nan=k == "labels") for k in a)


@pytest.mark.slow
def test_starts_baseline(workdir):
    run("data", "starts", "--workers", 2, "--n-starts", 3, "--T", 40)
    with np.load(paths.baseline()) as z:
        assert z["starts_pos"].shape == (2, 3, 40, 2, 2) and z["mean_pos"].shape == (2, 40, 2, 2)
        assert z["mean_frame"].shape == (2, 64, 64, 3) and z["mean_frame"].dtype == np.uint8
        for p in (C.AGENT, C.RANDOM):
            assert z["seeds"][p].tolist() == list(data.policy_seeds("starts", p)[:3])
            eps = [data.play(int(s), data.MAKE_POLICY[p](int(s)), 40) for s in z["seeds"][p]]
            np.testing.assert_allclose(z["starts_pos"][p], np.stack([io.track_positions(e.frames) for e in eps]))
            np.testing.assert_allclose(z["mean_frame"][p], np.concatenate([e.frames for e in eps]).mean(0), atol=0.51)
            np.testing.assert_allclose(z["mean_pos"][p], np.nanmean(z["starts_pos"][p], 0))


@pytest.mark.slow
def test_r20_then_diamond(workdir):
    from spectral_forensics.diamond_io import rollout_world_model
    assert "R20/s3000" in run("diamond", "--set", "R20", "--n-seq", 1, ok=False)          # no real sequences yet
    run("data", "r20", "--workers", 2, "--n", 2, "--T", 30)
    real = io.load_rollouts("R20", "real", "real", expect=2)
    assert [r.seed for r in real] == [3000, 3001] and all(r.policy == C.RANDOM for r in real)
    np.testing.assert_array_equal(real[0].actions, synthetic.random_actions(30, np.random.default_rng(3000)))
    size = ("--set", "R20", "--n-seq", 2, "--runs", 2, "--T", 9)
    run("diamond", "--workers", 2, *size)
    for r in range(2):
        gen = io.load_rollouts("R20", "diamond", f"r{r}", expect=2)
        assert [g.seed for g in gen] == [3000, 3001]
        for g, x in zip(gen, real):
            assert np.array_equal(g.frames[:4], x.frames[:4]) and np.array_equal(g.actions, x.actions[:9]) and g.policy == C.RANDOM
            np.testing.assert_array_equal(g.positions, io.track_positions(g.frames))
    again = rollout_world_model(C.GAME, real[1].frames[:9], real[1].actions[:9], seed=2 * 100_000 + 3001)
    assert np.abs(again.astype(int) - gen[1].frames).mean() < 0.5        # same noise; bit-equality isn't promised across processes
    assert not np.array_equal(io.load_rollouts("R20", "diamond", "r0")[1].frames, gen[1].frames)
    assert " 0 to do" in run("diamond", *size)
    paths.rollout_file("R20", "diamond", "r1", 3000).unlink()            # as if the job had been killed
    assert " 1 to do" in run("diamond", "--workers", 1, *size)


@pytest.mark.slow
@pytest.mark.parametrize("sig", [signal.SIGUSR1, signal.SIGTERM])
def test_signal_means_run_again(workdir, sig):
    p = subprocess.Popen([sys.executable, "-m", "jepa_pilot.data", "collect", "--workers", "2", "--random-steps", "100000", "--agent-steps", "0",
                          "--val-episodes", "0"], cwd=paths.REPO, stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    folder = data.shard_path(0, 0).parent
    for _ in range(300):
        if list(folder.glob("random_*.npz")):
            break
        time.sleep(0.1)
    p.send_signal(sig)
    out, _ = p.communicate(timeout=20)                                  # also waits for the workers, which share the pipe
    assert p.returncode == 85, out
    assert list(folder.glob("random_*.npz")) and not paths.dataset().exists()
