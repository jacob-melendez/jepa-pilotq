"""Known answers for the statistics: fake JEPAs whose verdict is clear in advance, and Project 1's published DIAMOND numbers."""
import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.stats import wilcoxon

from jepa_pilot import constants as C
from jepa_pilot import figures, io, paths, synthetic
from jepa_pilot import spectral_eval as sp
from jepa_pilot import tracking_eval as te
from jepa_pilot.io import Rollout, save_rollout

N, T, STEP = 8, 80, 100
RUNS = ("final_s0", "final_s1")
LABELS = [paths.run_label(r, STEP) for r in RUNS]


# ------------------------------------------------------------------------------------------------ fake world
def decoder(f):
    """A slightly blurry decoder: keeps most, not all, of the high band."""
    return (0.7 * f + 0.3 * gaussian_filter(f.astype(float), (0, 1, 1, 0))).round().astype(np.uint8)


def fade(f):
    """The boxers fade into the background, to 1% of their power, as DIAMOND's do."""
    a = 10 ** -np.linspace(0, 1, len(f))[:, None, None, None]
    return (synthetic.BG + (f - np.array(synthetic.BG, float)) * a).round().astype(np.uint8)


def fake_diamond(truth, rng, keep=16):
    """Follows the truth for `keep` steps, then slides into an unrelated game."""
    other = synthetic.simulate(synthetic.random_actions(len(truth), rng), rng)
    w = np.clip((np.arange(len(truth)) - keep) / 10, 0, 1)[:, None, None]
    return truth + w * (other - truth)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """Real sequences, DIAMOND and baseline for both sets. Tests copy this and add a JEPA."""
    root = tmp_path_factory.mktemp("base")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("JEPA_WORK", str(root / "work"))
        synthetic.make_baseline(paths.baseline(), n_starts=60, T=T)
        for s in te.SETS:
            for seed in list(C.SEEDS[s])[:N]:
                rng = np.random.default_rng(seed)
                a = synthetic.random_actions(T, rng)
                p = synthetic.simulate(a, rng)
                real = Rollout(seed, "real", "real", a, p, frames=synthetic.render(p), policy=C.SET_POLICY[s])
                save_rollout(s, real)
                for label in LABELS:
                    put(real, "jepa_real", p, decoder(real.frames), label)
                for run in (["orig"] if s == "P20" else []) + [f"r{k}" for k in range(8)]:
                    g = fake_diamond(p, rng)
                    save_rollout(s, Rollout(seed, "diamond", run, a, g, frames=fade(synthetic.render(g)), policy=C.SET_POLICY[s]))
    return root


def predict(kind, truth, guess, rng):
    """Player and opponent positions [T, 2, 2] of a fake JEPA, plus its frames before decoding."""
    if kind == "oracle":
        return truth, synthetic.render(truth)
    if kind == "average":
        f = np.load(paths.baseline())["mean_frame"][0]
        return guess, np.repeat(f[None], len(truth), 0)
    if kind == "frozen":
        p = np.repeat(truth[3:4], len(truth), 0)
        return p, synthetic.render(p)
    if kind == "hedge":                          # tracks 4 steps, then answers the average
        p = np.where((np.arange(len(truth)) < 8)[:, None, None], truth, guess)
        return p, synthetic.render(p)
    if kind == "walk":
        d = np.cumsum(rng.normal(0, 0.4, truth.shape), 0)
        p = np.clip(truth + np.where((np.arange(len(truth)) < 4)[:, None, None], 0, d - d[3]), synthetic.LO, synthetic.HI)
        return p, synthetic.render(p)
    raise ValueError(kind)


def put(r, arm, positions, frames, run, noise=0.2):
    """Save one fake arm for the real sequence r. Probe noise depends on the arm, run and sequence only."""
    rng = np.random.default_rng([r.seed, *map(ord, arm + run)])
    p = positions + (rng.normal(0, noise, positions.shape) if noise else 0)
    save_rollout("P20" if r.policy == C.AGENT else "R20", Rollout(r.seed, arm, run, r.actions, p, frames=frames, policy=r.policy))


def add_jepa(kind, h3=False):
    io.write_json(paths.results() / "selection.json", {"step": STEP, "runs": list(RUNS), "table": []})
    for r in (r for s in te.SETS for r in io.load_rollouts(s, "real", "real", expect=N)):
        g = te.average_guess(r)
        for k, label in enumerate(LABELS):
            rng = np.random.default_rng([r.seed, k])
            p, f = predict(kind, r.positions, g, rng)
            put(r, "jepa_latent", p, decoder(f), label, 0 if kind in ("average", "frozen") else 0.2)
            if h3:
                w, wf = predict("walk", r.positions, g, rng)
                put(r, "jepa_pixel", w, decoder(fade(wf)), label), put(r, "jepa_noise", p, decoder(f), label)


def link(src, dst):
    shutil.copytree(src / "work", dst / "work", copy_function=os.link)


@pytest.fixture(scope="module")
def base_h2(base, tmp_path_factory):
    """`base` plus everything H2 sees through the decoder."""
    root = tmp_path_factory.mktemp("base_h2")
    link(base, root)
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("JEPA_WORK", str(root / "work"))
        mean = np.load(paths.baseline())["mean_frame"]
        for s in te.SETS:
            for r in io.load_rollouts(s, "real", "real", expect=N):
                still, avg = (np.repeat(decoder(f[None]), T, 0) for f in (r.frames[3], mean[r.policy]))
                runs = ("orig",) if s == "P20" else ("r0", "r1")
                ruler = {q: decoder(io.load_rollout(paths.rollout_file(s, "diamond", q, r.seed)).frames) for q in runs}
                for label in LABELS:
                    put(r, "ruler_frozen", r.positions, still, label), put(r, "ruler_average", r.positions, avg, label)
                    for q, f in ruler.items():
                        put(r, "diamond_ruler", r.positions, f, f"{label}+{q}")
    return root


@pytest.fixture
def world(base, workdir):
    link(base, workdir)
    return add_jepa


@pytest.fixture
def world_h2(base_h2, workdir):
    link(base_h2, workdir)
    return add_jepa


# ------------------------------------------------------------------------------------------------ statistics by hand
def test_holm_and_paired_on_hand_made_numbers():
    h = te.holm({"P20": 0.03, "R20": 0.02})
    assert h["R20"] == {"p": 0.02, "p_holm": 0.04, "level": 0.025} and h["P20"] == {"p": 0.03, "p_holm": 0.04, "level": 0.05}
    h = te.holm({"P20": 0.03, "R20": 0.026})     # the smaller one misses 0.025, so the other can't be rejected at 0.05
    assert h["P20"]["p_holm"] == h["R20"]["p_holm"] == 0.052 and h["P20"]["level"] == 0.025
    a = np.arange(1, 11.0)
    t = te.paired(a - 1, a)
    assert t["direction"] == "better" and t["median_diff"] == -1 and t["p"] < 0.01 and t["n_better"] == 10
    assert te.paired(a - 1, a, "higher")["direction"] == "worse" and te.paired(a, a + 1e-13)["p"] == 1.0
    assert te.paired(a, np.r_[a[:-1] + .5, 0])["p"] == pytest.approx(wilcoxon(a - np.r_[a[:-1] + .5, 0]).pvalue)
    with pytest.raises(ValueError):
        te.paired([1, np.nan], [1, 2])


def test_conclusion_table_on_hand_made_p_values():
    t = lambda p, d="better": {"p": p, "direction": d}
    c = lambda d, g, other=(t(1), t(1)): te.family({"P20": (d, g), "R20": other}, "better", te.H1_TEXT)["P20"]
    assert c(t(.001), t(.02))["supported"] and "H1 supported" in c(t(.001), t(.02))["conclusion"]
    assert "both have lost" in c(t(.001), t(.3))["conclusion"] and "beats the average guess only" in c(t(.3), t(.001))["conclusion"]
    assert "not supported" in c(t(.3), t(.3))["conclusion"]
    assert not c(t(.001), t(.04))["supported"] and c(t(.001), t(.04), (t(.01), t(.02)))["supported"]        # Holm: 0.04 passes only second
    wrong = c(t(.001, "worse"), t(.001))         # significantly *worse* than DIAMOND is never a win
    assert not wrong["supported"] and "average guess only" in wrong["conclusion"]
    # a significant result in the wrong direction must not make the other set's test easier
    assert not te.family({"P20": (t(.001, "worse"), t(.001)), "R20": (t(.04), t(.04))}, "better", te.H1_TEXT)["R20"]["supported"]


def toy(n=8, seed=0):
    rng = np.random.default_rng(seed)
    truth = np.cumsum(rng.normal(size=(n, 80, 2)), 1)
    guess = np.zeros_like(truth)
    return truth, guess, 0.5 * truth + rng.normal(size=truth.shape)


def test_calibration_never_sees_the_scored_sequence():
    truth, guess, pred = toy()
    _, b = te.calibrate(pred, guess, truth, np.arange(8))
    truth2, pred2 = truth.copy(), pred.copy()
    truth2[3], pred2[3] = -50 * truth[3], 9 * pred[3]
    _, b2 = te.calibrate(pred2, guess, truth2, np.arange(8))
    assert np.array_equal(b[3], b2[3]) and not np.allclose(b[0], b2[0])
    ep = np.array([0, 0, 1, 1, 2, 2, 3, 3])      # VAL: pieces of one episode share a seed and must be left out together
    _, b = te.calibrate(pred, guess, truth, ep)
    _, b2 = te.calibrate(pred2, guess, truth2, ep)
    assert np.array_equal(b[2:4], b2[2:4])
    assert (b >= 0).all() and (b <= 1).all()


def test_calibration_recovers_the_factor_and_skips_missing_truth():
    truth, guess, _ = toy()
    cal, b = te.calibrate(2 * truth, guess, truth, np.arange(8))
    np.testing.assert_allclose(b[:, 4:], 0.5), np.testing.assert_allclose(cal[:, 4:], truth[:, 4:])
    hole, pred = truth.copy(), 2 * truth
    hole[1, 20:30], pred[1, 20:30] = np.nan, 1e6                    # a wild guess where the truth is unknown costs nothing
    cal, b = te.calibrate(pred, guess, hole, np.arange(8))
    np.testing.assert_allclose(b[:, 4:], 0.5)
    assert te.rms(te.sq_err(cal, hole)).max() < 1e-9
    assert (te.calibrate(-truth, guess, truth, np.arange(8))[1][:, 4:] == 0).all()


def test_order_of_sequences_and_seeds_changes_nothing():
    truth, guess, pred = toy()
    other = toy(seed=5)[2]
    a = te.score_arm([pred, other], guess, truth, np.arange(8))
    perm = np.random.default_rng(1).permutation(8)
    b = te.score_arm([other[perm], pred[perm]], guess[perm], truth[perm], perm)
    for k in ("rms", "raw", "e2"):
        np.testing.assert_allclose(a[k][perm], b[k], rtol=1e-9)
    # errors are averaged, never positions: two seeds that err in opposite directions stay bad
    opp = te.score_arm([truth + 5, truth - 5], guess, truth, np.arange(8))
    assert opp["raw"].min() > 7


def test_horizon():
    g2 = np.ones((4, 100))
    e2 = np.where(np.arange(100) < 40, 0.0, 0.95) * g2
    h = te.horizon(e2, g2)                       # 8 bad steps of 10 leave skill 0.24, 9 leave 0.145: the first window with 9 starts at 39
    assert h == 39 and te.skill(e2, g2, (39, 49)) < 0.2 < te.skill(e2, g2, (38, 48))
    assert te.horizon(0 * g2, g2) == 100 and te.horizon(g2, g2) == C.CTX
    assert (te.horizon(e2, g2, te.boot_index(4, 20)) == 39).all()
    assert te.overtaken(np.where(np.arange(100) < 7, 0.5, 1.5) * g2, g2) == 7 and te.overtaken(0 * g2, g2) == 100


# ------------------------------------------------------------------------------------------------ Project 1's published numbers
def p1_tracks():
    d = pd.read_csv(paths.p1_root() / "results" / "object_tracks_Boxing.csv").query("obj == 'white_boxer'")
    a = lambda k: np.stack([d.pivot(index="seq", columns="t", values=f"{c}_{k}").to_numpy() for c in "xy"], -1)
    return a("real"), a("gen")


def test_p1_loss_step():
    truth, gen = p1_tracks()
    s = te.lost_summary([te.loss_step(g, r) for g, r in zip(gen, truth)])
    assert s["lost"] == 20 and s["median_among_lost"] == 45
    # the fixed average position "wins" this rule, which is why it isn't the headline metric
    fixed = np.broadcast_to(np.nanmean(truth, (0, 1)), truth.shape)
    s = te.lost_summary([te.loss_step(g, r) for g, r in zip(fixed, truth)])
    assert s["lost"] == 15 and s["median_among_lost"] == pytest.approx(248, abs=1)
    s = te.lost_summary([te.loss_step(np.broadcast_to(r[3], r.shape), r) for r in truth])
    assert s["lost"] == 20 and s["median_among_lost"] == 7


def test_p1_calibrated_error_and_hedging_on_real_diamond():
    """With a leave-one-out average as the guess: DIAMOND 3.17 px, average 3.32 px (PLAN section 3)."""
    truth, gen = p1_tracks()
    n = len(truth)
    guess = np.stack([np.nanmean(truth[np.arange(n) != i], 0) for i in range(n)])
    hedge = np.where((np.arange(500) < 8)[None, :, None], np.where(np.isfinite(gen), gen, guess), guess)
    d, g, h = (te.score_arm([p], guess, truth, np.arange(n)) for p in (gen, guess, hedge))
    assert d["rms"].mean() == pytest.approx(3.17, abs=0.02) and g["rms"].mean() == pytest.approx(3.32, abs=0.02)
    raw, cal = te.paired(h["raw"], d["raw"]), te.paired(h["rms"], d["rms"])
    assert raw["direction"] == "better" and raw["p"] < 0.01         # the loophole is real on raw error ...
    assert not (cal["direction"] == "better" and cal["p"] <= 0.05)   # ... and closed by calibration


def test_p1_departure_steps():
    """This module's departure code on Project 1's committed CSVs."""
    res = paths.p1_root() / "results"
    err = lambda f: np.stack([1 - pd.read_csv(res / f).pivot(index="seq", columns="t", values=f"corr_{b}").to_numpy() for b in sp.NAMES], -1)
    dep = sp.departures(err("metrics_Boxing.csv"), sp.chance_curve(err("chance_metrics_Boxing.csv")))
    assert np.isfinite(dep).all() and dict(zip(sp.NAMES, np.median(dep, 0))) == sp.P1_DEPARTURES
    assert len(sp.chance_pairs(20)) == 40


# ------------------------------------------------------------------------------------------------ fakes with a known verdict
def test_averaging_noisy_diamond_runs_is_not_a_jepa_win(world):
    """DIAMOND knows exactly what the JEPA knows, but every run adds its own noise. The mean of 8 keeps 1/8 of it, and that isn't a win."""
    world("oracle")
    for s in te.SETS:
        for r in io.load_rollouts(s, "real", "real", expect=N):
            p, _ = predict("walk", r.positions, None, np.random.default_rng(r.seed))
            for label in LABELS:
                put(r, "jepa_latent", p, decoder(r.frames), label, 0)
            for k in range(8):
                g = p + np.random.default_rng([r.seed, k]).normal(0, 4, p.shape)
                save_rollout(s, Rollout(r.seed, "diamond", f"r{k}", r.actions, g, frames=r.frames, policy=r.policy))
    o = te.run_h1(N, check_p1=False)["h1"]
    for s in te.SETS:
        t = o[s]["jepa_vs_diamond_mean"]
        assert t["direction"] == "better" and t["p"] <= 0.025                    # what used to be called support
        assert not o[s]["supported"] and o[s]["only_through_sampling_noise"] and "only through the sampling noise" in o[s]["conclusion"]


def test_noise_correction_gives_the_noise_free_error():
    """Runs that spread far more than the truth: with their noise removed, their mean scores as the knowledge behind them does."""
    rng = np.random.default_rng(0)
    know = np.cumsum(rng.normal(0, 0.5, (200, 64, 2)), 1)
    truth, guess, seeds = know + rng.normal(0, 2, know.shape), 0 * know, np.arange(200)
    runs = know + rng.normal(0, 8, (8, *know.shape))
    noise, score = runs.var(0, ddof=1).sum(-1) / 8, lambda pos, less=0: np.nanmean((te.sq_err(pos, truth) - less)[:, slice(*C.SCORE)])
    want = score(te.calibrate(know, guess, truth, seeds)[0])
    pos, b = te.calibrate(runs.mean(0), guess, truth, seeds, noise)
    old, b0 = te.calibrate(runs.mean(0), guess, truth, seeds)
    assert score(pos, b ** 2 * noise) == pytest.approx(want, rel=0.03) and score(old, b0 ** 2 * noise) > 1.1 * want


def test_a_jepa_that_is_worse_than_diamond_contradicts_h1(world):
    world("average")
    for s in te.SETS:
        for r in io.load_rollouts(s, "real", "real", expect=N):
            for k in range(8):
                save_rollout(s, Rollout(r.seed, "diamond", f"r{k}", r.actions, r.positions, frames=r.frames, policy=r.policy))
    o = te.run_h1(N, check_p1=False)
    for s in te.SETS:
        assert o["h1"][s]["significantly_worse_than"] == ["DIAMOND"] and "contradicts H1" in o["h1"][s]["conclusion"]
        early = o["sets"][s]["player"]["diamond_mean"]["steps_4_13"]
        assert early["sequences_closer_than_the_average_guess"] == N and early["median_raw_px"] < 0.01
    assert o["h1"]["sets_agree"]


def test_motion_level_sees_a_player_that_stops():
    rng = np.random.default_rng(0)
    truth = np.stack([synthetic.simulate(synthetic.random_actions(500, rng), rng)[:, 0] for _ in range(6)])
    level = lambda p: np.min(np.median(te.motion_level(p, truth), 0))
    assert level(truth) == 1 and level(np.roll(truth, 1, 0)) > 0.5
    for t in (40, 200, 340):
        p = truth.copy()
        p[:, t:] = truth[:, t:t + 1] + 10        # one jump, then still: a large variance over the whole rollout
        assert level(p) == 0
    assert np.isnan(te.motion_level(truth * np.nan, truth)).all()


def h1(kind, world, **kw):
    world(kind, **kw)
    return te.run_h1(N, check_p1=False)


def test_oracle_wins_h1_and_h3_finds_planted_pixel_damage(world):
    o = h1("oracle", world, h3=True)
    for s in te.SETS:
        assert o["h1"][s]["supported"] and o["h3_tracking"][s]["supported"]
        p = o["sets"][s]["player"]
        assert p["average_guess"]["skill_4_63"] == 0 and p["average_guess"]["horizon_step"] == C.CTX
        assert p["jepa_latent"]["horizon_step"] == T and p["jepa_latent"]["loss_4px"]["lost"] == 0
        assert 16 < p["diamond_mean"]["horizon_step"] < 40
        assert p["frozen"]["variance_ratio"] == 0 and p["jepa_latent"]["variance_ratio"] == pytest.approx(1, abs=0.1)
    json.loads((paths.results() / "h1.json").read_text(), parse_constant=pytest.fail)       # strict JSON: no NaN
    df = pd.read_csv(paths.results() / "tracking_scores.csv")
    assert len(df[(df.set == "P20") & (df.arm == "jepa_latent") & (df.object == "player")]) == 2 * N
    io.write_json(paths.results() / "selection.json", {"step": STEP, "runs": RUNS[::-1]})
    assert te.selected_labels() == LABELS                           # the order of the seeds in the file doesn't matter
    with pytest.raises(RuntimeError, match="median step 45"):       # synthetic DIAMOND isn't Project 1's
        te.run_h1(N, check_p1=True)


@pytest.mark.parametrize("kind", ["average", "frozen", "hedge"])
def test_models_that_know_nothing_never_win_h1(world, kind):
    o = h1(kind, world)
    for s in te.SETS:
        assert not o["h1"][s]["supported"], o["h1"][s]
        assert not (kind == "average" and "only" in o["h1"][s]["conclusion"])
    assert o["h3_tracking"] == {"not_run": "jepa_pixel or jepa_noise rollouts don't exist for every set"}


def test_missing_diamond_player_counts_as_the_average_guess(world):
    world("oracle")
    S = te.EvalSet("P20", N)
    f = paths.rollout_file("P20", "diamond", "r3", S.seeds[2])
    r = io.load_rollout(f)
    r.positions[20:30, 0] = np.nan
    f.unlink(), save_rollout("P20", r)
    arms, d = te.collect_arms(S, LABELS)
    others = np.mean([S.positions("diamond", f"r{k}")[2, 25, 0] for k in range(8) if k != 3], 0)
    np.testing.assert_allclose(arms["diamond_mean"][0][2, 25, 0], (7 * others + S.guess[2, 25, 0]) / 8, rtol=1e-6)
    assert d["missing"]["player"]["share_steps_4_63"] == pytest.approx(10 / (8 * N * 60))


def test_misaligned_or_missing_rollouts_are_errors(world):
    world("oracle")
    S = te.EvalSet("P20", N)
    r = S.load("jepa_latent", LABELS[0])[0]
    paths.rollout_file("P20", "jepa_latent", LABELS[0], r.seed).unlink()
    with pytest.raises(FileNotFoundError):
        S.load("jepa_latent", LABELS[0])
    r.actions = np.roll(r.actions, 1)
    save_rollout("P20", r)
    with pytest.raises(ValueError, match="actions"):
        S.load("jepa_latent", LABELS[0])


@pytest.mark.slow
def test_h2_oracle_wins_and_static_pictures_are_not_testable(world_h2):
    world_h2("oracle", h3=True)
    args = ["--n", str(N), "--no-p1-check"]
    assert te.main(["h1", *args]) == sp.main(args) == figures.main([]) == 0
    assert all((paths.results() / f).stat().st_size > 10_000 for f in ("figure.png", "figure.pdf"))
    with Image.open(paths.results() / "rollout.gif") as g:
        assert g.n_frames == T
    before = (paths.results() / "h2.json").stat().st_mtime_ns
    assert sp.main(args) == 0 and (paths.results() / "h2.json").stat().st_mtime_ns == before        # finished work is skipped
    o = io.read_json(paths.results() / "h2.json")
    for s in te.SETS:
        r = o["sets"][s]
        assert r["supported"] and r["conditions"]["all_ok"], r["verdict"]
        assert r["median_score_log10"]["jepa_latent"]["high"] == 0 and r["median_score_log10"]["diamond_ruler"]["high"] < -0.5
        assert "Power holds and the player moves" in r["power_table"]["jepa_latent"]["conclusion"]
        assert "together" in r["power_table"]["diamond_ruler"]["conclusion"]
        assert r["band_order"]["jepa_latent"]["median_departure"]["high"] == T                  # a perfect model never departs
        assert o["h3_spectral"][s]["supported"]
    for kind in ("frozen", "average"):
        world_h2(kind, h3=True)
        o = sp.run_h2(N, check_p1=False)
        for s in te.SETS:
            c = o["sets"][s]["conditions"]
            assert not o["sets"][s]["supported"] and "predicted_player_moves" in o["sets"][s]["verdict"]
            assert c["decoder_keeps_high_band"]["ok"] and c["diamond_fade_visible"]["ok"]        # only the motion check catches them


@pytest.mark.slow
def test_h2_needs_a_ruler_that_can_see_fading(world_h2):
    """If the decoder always draws a full boxer, DIAMOND's fade disappears and no claim is allowed."""
    world_h2("oracle")
    for s, run in (("P20", "orig"), ("R20", "r0"), ("R20", "r1")):
        for label in LABELS:
            for r, a in zip(io.load_rollouts(s, "diamond_ruler", f"{label}+{run}"), io.load_rollouts(s, "jepa_real", label)):
                r.frames = a.frames
                save_rollout(s, r)
    o = sp.run_h2(N, check_p1=False)
    assert all("diamond_fade_visible" in o["sets"][s]["verdict"] for s in te.SETS)
    for s in te.SETS:                            # nothing seen through this decoder may sound like a result
        r = o["sets"][s]
        said = {k: v["conclusion"].startswith("Not testable") for k, v in r["power_table"].items()}
        assert r["band_order"]["conclusion"].startswith("Not testable") and all(v != k.startswith("diamond_raw") for k, v in said.items())


@pytest.mark.slow
def test_h2_is_not_won_by_stopping_or_by_texture(world_h2):
    """Two ways to have more high-band power than a fading DIAMOND without keeping any detail."""
    rng = np.random.default_rng(0)
    for kind, reason in (("stops", "predicted_player_moves"), ("texture", "no_added_texture")):
        world_h2("oracle", h3=True)
        for s in te.SETS:
            for r in io.load_rollouts(s, "real", "real", expect=N):
                p, f = r.positions.copy(), decoder(r.frames)
                if kind == "stops":
                    p[20:], f[20:] = p[19] + [6, 0], f[19]
                else:
                    f = (f + rng.normal(0, 15, f.shape)).clip(0, 255).round().astype(np.uint8)
                for label in LABELS:
                    put(r, "jepa_latent", p, f, label, 0)
        o = sp.run_h2(N, check_p1=False)
        for s in te.SETS:
            v, c = o["sets"][s]["verdict"], o["sets"][s]["conditions"]
            t = o["sets"][s]["jepa_vs_diamond_same_ruler"]
            assert t["direction"] == "better" and t["p"] < 0.01                  # it would have won
            assert v == f"not testable: {reason} failed" and c["decoder_keeps_high_band"]["ok"], (kind, v)
            assert o["h3_spectral"][s]["conclusion"].startswith("Not testable") == (kind == "texture")


def test_nearest_frame_control():
    p = np.random.default_rng(0).uniform(15, 45, (30, 2, 2))
    np.testing.assert_array_equal(sp.nearest_frames(p, p), np.arange(30))
    np.testing.assert_array_equal(sp.nearest_frames(p[[7, 3]] + 0.01, p), [7, 3])


# ------------------------------------------------------------------------------------------------ selection
def make_val(quality: dict[tuple[str, int], float], episodes=3, done=True):
    """VAL pieces for checkpoints whose tracking quality in [0, 1] is given."""
    synthetic.make_baseline(paths.baseline(), n_starts=40, T=500)
    mean = np.load(paths.baseline())["mean_pos"]
    for policy in (C.AGENT, C.RANDOM):
        for e in range(episodes):
            rng = np.random.default_rng([policy, e])
            a = synthetic.random_actions(192, rng)
            p, seed = synthetic.simulate(a, rng), 20000 + 100 * policy + e
            for t0 in (0, 64, 128):
                s = slice(t0, t0 + 64)
                save_rollout("VAL", Rollout(seed, "real", "real", a[s], p[s], t0=t0, policy=policy))
                for (run, step), q in quality.items():
                    # a bad model follows an unrelated path; the same for every run, so that quality alone decides
                    x = q * p[s] + (1 - q) * (mean[policy, s] + np.random.default_rng([7, seed, t0]).normal(0, 4, (64, 2, 2)))
                    save_rollout("VAL", Rollout(seed, "jepa_latent", paths.run_label(run, step), a[s], x, t0=t0, policy=policy))
    for run, step in quality:
        paths.run_dir(run).mkdir(parents=True, exist_ok=True)
        paths.checkpoint(run, step).touch()
        if done:
            (paths.run_dir(run) / "DONE").touch()


def test_sweep_selection(workdir, capsys):
    q = {(f"sweep_p{p}_l{w}", s): 0.2 for p in (4, 8) for w in ("0.09", "3", "100") for s in (50, 100)}
    q["sweep_p4_l3", 100], q["sweep_p8_l100", 50] = 0.8, 0.95       # the second is better, but not at its last kept step
    make_val(q)
    probe = lambda r2: {"effective_rank": {"entropy": 50.0}, "agent": {"linear": {"player": {"r2": [0.9, r2], "median_px_err": 1.2}}}}
    io.write_json(paths.eval_dir("sweep_p4_l3", 100) / "probes.json", probe(0.7))
    assert te.main(["select", "--stage", "sweep"]) == 0
    s = io.read_json(paths.results() / "selection_sweep.json")
    assert (s["patch"], s["sigreg_weight"], s["run"]) == (4, 3.0, "sweep_p4_l3") and len(s["table"]) == 12 and not s["ties"]
    text = capsys.readouterr().out
    assert s["margin_to_second"] > 0 and not s["missing"] and "probes.json missing" in text
    gate = next(r["gates"]["ok"] for r in s["table"] if r["run"] == "sweep_p4_l3" and r["step"] == 100)
    assert gate == {"rank": True, "r2": False, "px": True}          # reported, but the choice is by validation skill alone
    assert next(r for r in s["table"] if r["run"] == "sweep_p4_l3" and r["step"] == 100)["beats_average_4_13"]
    # an unfinished run stops the choice, unless that is accepted explicitly; then it is recorded
    (paths.run_dir("sweep_p4_l3") / "DONE").unlink()
    with pytest.raises(SystemExit, match="refusing"):
        te.main(["select", "--stage", "sweep", "--force"])
    assert te.main(["select", "--stage", "sweep", "--force", "--allow-missing"]) == 0
    s = io.read_json(paths.results() / "selection_sweep.json")
    assert s["missing"] == ["sweep_p4_l3"] and (s["patch"], s["sigreg_weight"]) == (8, 0.09)     # an exact tie: cheaper patch, smaller weight
    assert len(s["ties"]) == 5


def test_sweep_selection_ignores_deleted_runs_and_reports_gaps(workdir):
    names = [f"sweep_p{p}_l{w}" for p in (4, 8) for w in ("0.09", "3", "100")]
    q = {(n, s): 0.3 for n in names for s in (50, 100)}
    q["sweep_p8_l3", 100] = 0.9
    q |= {(n, 200): 0.95 for n in names[:1]}     # from an earlier, longer sweep whose folder was deleted
    make_val(q)
    paths.checkpoint(names[0], 200).unlink()
    choose = lambda *a: te.main(["select", "--stage", "sweep", "--force", *a])
    result = lambda: io.read_json(paths.results() / "selection_sweep.json")
    assert choose() == 0 and result()["run"] == "sweep_p8_l3" and "warning" not in result()
    # the best run's last checkpoint wasn't scored: refused, or recorded
    shutil.rmtree(paths.rollout_dir("VAL", "jepa_latent", "sweep_p8_l3@0000100"))
    with pytest.raises(SystemExit, match="refusing"):
        choose()
    assert choose("--allow-missing") == 0 and result()["missing"] == ["sweep_p8_l3"] and "100" in result()["problems"][0]
    # an extra run that is still training
    paths.run_dir("sweep_p8_l30").mkdir()
    assert choose("--allow-missing") == 0 and result()["missing"] == ["sweep_p8_l3", "sweep_p8_l30"]


def test_sweep_selection_refuses_unequal_lengths_and_says_when_nothing_works(workdir):
    names = [f"sweep_p{p}_l{w}" for p in (4, 8) for w in ("0.09", "3", "100")]
    make_val({(n, 100): 0.0 for n in names} | {("sweep_p8_l30", 200): 0.5})
    with pytest.raises(SystemExit, match="different lengths"):
        te.main(["select", "--stage", "sweep"])
    shutil.rmtree(paths.run_dir("sweep_p8_l30"))
    assert te.main(["select", "--stage", "sweep"]) == 0
    s = io.read_json(paths.results() / "selection_sweep.json")
    assert (s["score"] <= 0) == ("warning" in s)


def test_final_selection_for_fewer_seeds(workdir):
    make_val({("final_s0", 50): 0.8, ("final_s0", 100): 0.3, ("final_s1", 50): 0.3, ("final_s1", 100): 0.95})
    assert te.main(["select", "--stage", "final", "--runs", "final_s0"]) == 0
    s = io.read_json(paths.results() / "selection.json")
    assert s["runs"] == ["final_s0"] and s["step"] == 50 and s["missing"] == ["final_s1", "final_s2"]


def test_final_selection_uses_one_step_for_all_seeds(workdir):
    q = {(f"final_s{i}", s): v for i in range(3) for s, v in ((50, .5), (75, .6), (100, .3))}
    q["final_s0", 100] = 0.95                    # one lucky seed must not decide
    make_val(q)
    assert te.main(["select", "--stage", "final"]) == 0
    s = io.read_json(paths.results() / "selection.json")
    assert s["step"] == 75 and s["runs"] == ["final_s0", "final_s1", "final_s2"]
    assert te.selected_labels() == [f"final_s{i}@0000075" for i in range(3)]
    shutil.rmtree(paths.rollout_dir("VAL", "jepa_latent", "final_s1@0000050"))
    with pytest.raises(SystemExit, match="refusing"):
        te.main(["select", "--stage", "final", "--force"])
    # once a test set has been scored, the choice can't move
    shutil.rmtree(paths.run_dir("final_s1"))
    for r in io.load_rollouts("VAL", "jepa_latent", "final_s0@0000100"):       # make step 100 best among the other two
        r.run = "final_s2@0000100"
        save_rollout("VAL", r)
    a = synthetic.random_actions(64, np.random.default_rng(0))
    save_rollout("P20", Rollout(1000, "jepa_latent", "final_s0@0000075", a, np.zeros((64, 2, 2))))
    with pytest.raises(SystemExit, match="second choice"):
        te.main(["select", "--stage", "final", "--force", "--allow-missing"])
