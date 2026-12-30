"""H1 (does the JEPA track the player better than DIAMOND?), the tracking half of H3, and model selection.

Truth is the tracker on the real frame; steps where it finds nothing are left out for every arm. Every arm is first pulled towards the
average guess (baseline.npz) by a factor in [0, 1] fitted on the *other* sequences, so that hedging alone can't win.

    python -m jepa_pilot.tracking_eval select --stage sweep|final     VAL rollouts -> results/selection*.json
    python -m jepa_pilot.tracking_eval h1                             P20 and R20 -> results/h1.json, results/tracking_*.csv
"""
from __future__ import annotations

import argparse
import re
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from . import constants as C
from . import io, paths

ALPHA = 0.05
SETS = ("P20", "R20")
BOOT = 5000
LOSS_PX, LOSS_PERSIST = 4.0, 10                  # Project 1's rule: more than 4 px off for 10 steps
P1_KNOWN = {"lost": 20, "median": 45.0}          # what that rule gives on DIAMOND's original P20 rollouts
GATES = {"rank": 10.0, "r2": 0.8, "px": 1.5}     # PLAN section 9; it only says "well above 1" for the rank, 10 of 192 is our reading
SWEEP_PATCHES, SWEEP_WEIGHTS = (8, 4), ("0.09", "3", "100")
FINAL_RUNS = tuple(f"final_s{i}" for i in range(3))
H1_TEXT = {(True, True): "H1 supported: the JEPA tracks better than DIAMOND and better than the average guess",
           (True, False): "The JEPA beats DIAMOND only: both have lost the player",
           (False, True): "The JEPA beats the average guess only: it tracks, but isn't shown to track better than DIAMOND",
           (False, False): "H1 not supported (this isn't proof that they are equal)"}
H3_TEXT = {(True, True): "Supported: pixel feedback is worse than latent feedback and worse than equally large errors taken from "
                          "another sequence",
           (True, False): "Worse than latent feedback, but not shown to be worse than equally large errors taken from another sequence",
           (False, True): "Not supported: worse than equally large errors of another sequence, but not worse than latent feedback",
           (False, False): "Not supported: pixel feedback isn't shown to be worse"}


# ------------------------------------------------------------------------------------------------ statistics
def boot_index(n: int, reps: int = BOOT) -> np.ndarray:
    return np.random.default_rng(0).integers(0, n, (reps, n))


def paired(a, b, better: str = "lower") -> dict:
    """Two-sided Wilcoxon signed-rank test on one score per sequence. `direction` says how `a` compares with `b`."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or a.ndim != 1 or not np.isfinite(a + b).all():
        raise ValueError(f"paired scores must be finite and of equal length: {a.shape}, {b.shape}")
    d = np.round(a - b, 9)                       # so that rounding noise can't turn identical arms into a "difference"
    nz = d[d != 0]
    p = float(stats.wilcoxon(nz).pvalue) if len(nz) else 1.0
    up = float((np.sign(nz) * stats.rankdata(np.abs(nz))).sum()) * (1 if better == "higher" else -1)
    ci = np.percentile(np.median(d[boot_index(len(d))], 1), [2.5, 97.5])
    return {"n": len(d), "p": p, "direction": "better" if up > 0 else "worse" if up < 0 else "equal", "median_a": np.median(a),
            "median_b": np.median(b), "median_diff": np.median(d), "median_diff_ci95": ci.tolist(),
            "n_better": int((d > 0).sum() if better == "higher" else (d < 0).sum())}


def joint_p(*tests: dict, want: str) -> float:
    """p of the claim that *all* tests go the way we want: the largest one, and 1 if any points the other way."""
    return max(t["p"] for t in tests) if all(t["direction"] == want for t in tests) else 1.0


def holm(p: dict[str, float]) -> dict[str, dict]:
    """Holm's step-down over named p-values: adjusted p, and the level each one was finally tested at."""
    out, adj, level, open_ = {}, 0.0, ALPHA / len(p), True
    for i, k in enumerate(sorted(p, key=lambda k: (p[k], k))):
        if open_:
            level = ALPHA / (len(p) - i)
        adj = max(adj, min(1.0, (len(p) - i) * p[k]))
        open_ = open_ and p[k] <= level
        out[k] = {"p": p[k], "p_holm": adj, "level": level}
    return out


def family(tests: dict[str, tuple[dict, dict]], want: str, text: dict) -> dict:
    """One claim per set, each needing two significant tests in direction `want`; Holm across the sets. A single comparison counts at
    the level its set was tested at, so the four-way table can't contradict the claim itself."""
    h = holm({s: joint_p(*t, want=want) for s, t in tests.items()})
    for s, t in tests.items():
        hit = tuple(x["direction"] == want and x["p"] <= h[s]["level"] for x in t)
        h[s] |= {"supported": all(hit), "conclusion": text[hit]}
        assert h[s]["supported"] == (h[s]["p_holm"] <= ALPHA)
    return h


# ------------------------------------------------------------------------------------------------ scoring
def windows(T: int) -> list[tuple[int, int]]:
    return [(a, min(a + C.WINDOW, T)) for a in range(C.CTX, T, C.WINDOW)]


def calibrate(pred, guess, truth, groups, noise=0.0) -> tuple[np.ndarray, np.ndarray]:
    """position = guess + b (pred - guess), arrays [n, T, 2]. b is the least-squares factor per 10-step window, clipped to [0, 1] and
    fitted without any sequence of the same group (group = sequence, or = episode for VAL pieces). `noise` [n, T] is the sampling noise in
    pred, in squared px: it is left out of the fit, since it would make b too small. Returns (positions, b [n, T])."""
    groups = np.asarray(groups)
    others = (groups[:, None] != groups[None]).astype(float)
    if not others.any(1).all():
        raise ValueError("calibration needs at least two groups")
    ok = np.isfinite(truth).all(-1, keepdims=True)
    d, y = np.where(ok, pred - guess, 0), np.where(ok, truth - guess, 0)
    b = np.ones(pred.shape[:2])
    for a, e in windows(pred.shape[1]):
        num, den = others @ (d * y)[:, a:e].sum((1, 2)), others @ ((d * d).sum(2) - np.where(ok[..., 0], noise, 0))[:, a:e].sum(1)
        b[:, a:e] = np.where(den > 1e-9, np.clip(num / np.maximum(den, 1e-9), 0, 1), 0)[:, None]
    return guess + b[..., None] * (pred - guess), b


def sq_err(pos, truth) -> np.ndarray:
    """[n, T], NaN where the truth is missing."""
    return ((pos - truth) ** 2).sum(-1)


def rms(e2, steps=C.SCORE) -> np.ndarray:
    """One score per sequence."""
    if e2.shape[1] < steps[1]:
        raise ValueError(f"need {steps[1]} steps, got {e2.shape[1]}")
    return np.sqrt(np.nanmean(e2[:, steps[0]:steps[1]], 1))


def skill(e2, guess2, steps=C.SCORE) -> float:
    s = slice(*steps)
    return float(1 - np.nansum(e2[:, s]) / np.nansum(guess2[:, s]))


def horizon(e2, guess2, idx=None) -> np.ndarray | int:
    """First step t whose 10-step window [t, t+10) has skill below 0.2; T if none does. With `idx` [reps, n]: one per resample."""
    n, T = e2.shape
    win = lambda x: np.cumsum(np.pad(np.nan_to_num(x), ((0, 0), (1, 0))), 1)
    we, wg = (w[:, C.CTX + C.WINDOW:] - w[:, C.CTX:-C.WINDOW] for w in (win(e2), win(guess2)))
    w = np.ones((1, n)) if idx is None else np.stack([np.bincount(i, minlength=n) for i in idx]).astype(float)
    low = w @ we > (1 - C.SKILL_MIN) * (w @ wg)
    h = np.where(low.any(1), low.argmax(1) + C.CTX, T)
    return int(h[0]) if idx is None else h


def overtaken(raw2, guess2) -> int:
    """First step where the raw pooled error is no smaller than the average guess's; T if never. Finer than the horizon, whose 10-step
    windows can't show tracking that lasts only a few steps."""
    worse = np.nansum(raw2, 0) >= np.nansum(guess2, 0)
    worse[:C.CTX] = False
    return int(worse.argmax()) if worse.any() else raw2.shape[1]


def loss_step(pred, truth) -> float:
    """Project 1's 4 px rule for one sequence [T, 2]; NaN = never lost. A missing prediction counts as wrong, as in Project 1."""
    from spectral_forensics.tracking import object_break
    seen, real = np.isfinite(pred).all(-1), np.isfinite(truth).all(-1)
    return object_break(pd.DataFrame({"t": np.arange(len(pred)), "obj": "player", "present_real": real.astype(int),
                                      "present_gen": seen.astype(int), "err_px": np.hypot(*(pred - truth).T)}),
                        d=LOSS_PX, persist=LOSS_PERSIST, start=C.CTX)[0]


def motion_ratio(pred, truth) -> np.ndarray:
    """Variance over time of the predicted position divided by that of the true one, per sequence, from step 4 on (x and y summed).
    NaN if a sequence never has both positions."""
    ok = (np.isfinite(pred) & np.isfinite(truth)).all(-1)
    ok[:, :C.CTX] = False
    return np.array([p[k].var(0).sum() / t[k].var(0).sum() if k.any() else np.nan for p, t, k in zip(pred, truth, ok)])


def motion_level(pred, truth, width: int = 50) -> np.ndarray:
    """Does the predicted position keep moving? Its variance inside 50-step windows over the true one's: the median window of each half of the
    rollout, [n, 2]. Take the median over sequences first, then the lower half: the smaller of two noisy ratios reads too low. One jump, or
    motion that stops half-way, passes motion_ratio but not this."""
    ok = (np.isfinite(pred) & np.isfinite(truth)).all(-1)
    T, out = pred.shape[1], []
    w = min(width, T - C.CTX)
    starts = np.linspace(C.CTX, T - w, int(np.ceil((T - C.CTX) / w))).round().astype(int)
    var = lambda x, k: x[k].var(0).sum() if k.sum() > 1 else np.nan
    for p, t, k in zip(pred, truth, ok):
        v = np.array([[var(x[a:a + w], k[a:a + w]) for x in (p, t)] for a in starts])
        with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)      # nothing found in half a rollout: NaN, which passes no test
            out.append([np.divide(*np.nanmedian(h, 0)) for h in np.array_split(v, min(2, len(v)))])
    return np.array(out)


def lost_summary(steps: np.ndarray) -> dict:
    s = np.asarray(steps, float).ravel()
    q = np.nanpercentile(s, [25, 50, 75]).tolist() if np.isfinite(s).any() else [None] * 3
    return {"lost": int(np.isfinite(s).sum()), "n": s.size, "median_among_lost": q[1], "q25": q[0], "q75": q[2]}


def score_arm(preds: list[np.ndarray], guess, truth, groups) -> dict:
    """preds: one [n, T, 2] per run or seed. Each run is calibrated and scored on its own; then the *errors* are averaged."""
    fills = [np.where(np.isfinite(p), p, guess) for p in preds]
    cal = [calibrate(p, guess, truth, groups) for p in fills]
    e2, raw2 = np.stack([sq_err(c, truth) for c, _ in cal]), np.stack([sq_err(p, truth) for p in fills])
    return {"e2": e2.mean(0), "raw2": raw2.mean(0), "b": np.stack([b for _, b in cal]),
            "rms_runs": np.stack([rms(e) for e in e2]), "raw_runs": np.stack([rms(e) for e in raw2]),
            "rms": np.mean([rms(e) for e in e2], 0), "raw": np.mean([rms(e) for e in raw2], 0),
            "loss": np.array([[loss_step(q, t) for q, t in zip(p, truth)] for p in preds]),
            "motion": np.stack([motion_ratio(p, truth) for p in preds])}


# ------------------------------------------------------------------------------------------------ loading
class EvalSet:
    """Real sequences of P20 or R20, and arms that are checked to belong to exactly the same sequences and actions."""

    def __init__(self, name: str, n: int):
        self.name, self.n = name, n
        self.real = io.load_rollouts(name, "real", "real", expect=n)
        self.seeds = [r.seed for r in self.real]
        self.truth = np.stack([r.positions for r in self.real]).astype(float)
        self.T = self.truth.shape[1]
        self.guess = np.stack([average_guess(r) for r in self.real])

    def load(self, arm: str, run: str) -> list[io.Rollout]:
        rs = io.load_rollouts(self.name, arm, run, expect=self.n)
        for a, b in zip(self.real, rs):
            if (a.seed, a.t0) != (b.seed, b.t0) or not np.array_equal(a.actions, b.actions):
                raise ValueError(f"{self.name}/{arm}/{run}: sequence {b.seed} doesn't have the seed or actions of real sequence {a.seed}")
        return rs

    def positions(self, arm: str, run: str, probe: bool = False) -> np.ndarray:
        p = np.stack([r.positions for r in self.load(arm, run)]).astype(float)
        if probe and not np.isfinite(p).all():
            raise ValueError(f"{self.name}/{arm}/{run}: a linear probe gave NaN or inf, so the latents have diverged")
        return p

    def has(self, arm: str) -> bool:
        return bool(io.list_runs(self.name, arm))


def average_guess(r: io.Rollout) -> np.ndarray:
    """Mean position of the same policy at the same episode step, [T, object, xy]."""
    with np.load(paths.baseline()) as z:
        g = z["mean_pos"][r.policy, r.t0:r.t0 + len(r.actions)].astype(float)
    if len(g) != len(r.actions) or not np.isfinite(g).all():
        raise ValueError(f"baseline.npz has no finite average for steps {r.t0}..{r.t0 + len(r.actions)} of policy {r.policy}")
    return g


def selected_labels() -> list[str]:
    f = paths.results() / "selection.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} is missing: run `tracking_eval select --stage final` first")
    s = io.read_json(f)
    return [paths.run_label(r, s["step"]) for r in sorted(s["runs"])]


def frozen(truth: np.ndarray, guess: np.ndarray) -> np.ndarray:
    """The last context position the tracker found, held for ever. [n, T, 2]"""
    out = np.array(guess)
    for i, p in enumerate(truth):
        seen = np.flatnonzero(np.isfinite(p[:C.CTX]).all(-1))
        out[i] = p[seen[-1]] if len(seen) else guess[i, C.CTX - 1]
    return out


# ------------------------------------------------------------------------------------------------ H1 and H3 (tracking)
def collect_arms(S: EvalSet, labels: list[str]) -> tuple[dict, dict]:
    """{arm: [one [n, T, object, xy] per run]} and how often DIAMOND's objects were missing."""
    runs = np.stack([S.positions("diamond", f"r{k}") for k in range(C.N_DIAMOND_RUNS)])
    gone = ~np.isfinite(runs).all(-1)
    filled = np.where(gone[..., None], S.guess[None], runs)
    arms = {"jepa_latent": [S.positions("jepa_latent", l, probe=True) for l in labels],
            "diamond_mean": [filled.mean(0)],
            "diamond_single": [runs[0]],
            "jepa_real": [S.positions("jepa_real", l, probe=True) for l in labels],
            "jepa_decoded": [np.stack([io.track_positions(r.frames) for r in S.load("jepa_latent", l)]).astype(float) for l in labels],
            "frozen": [np.stack([frozen(S.truth[:, :, o], S.guess[:, :, o]) for o in range(2)], 2)],
            "unrelated": [np.roll(S.truth, -1, 0)],
            "average_guess": [S.guess]}
    if S.name == "P20":
        arms["diamond_orig"] = [S.positions("diamond", "orig")]
    for arm in ("jepa_pixel", "jepa_oncetrip", "jepa_noise"):
        if S.has(arm):                           # H3 may be cut for time; anything partial is still an error
            arms[arm] = [S.positions(arm, l, probe=True) for l in labels]
    s = slice(*C.SCORE)
    missing = {o: {"share_steps_4_63": gone[:, :, s, i].mean(), "share_all_steps": gone[:, :, C.CTX:, i].mean(),
                   "sequences_with_a_gap_in_4_63": int(gone[:, :, s, i].any((0, 2)).sum())} for i, o in enumerate(C.OBJECTS)}
    # The mean of 8 samples still carries 1/8 of their variance, which counts against DIAMOND. Kept to report its size.
    return arms, {"missing": missing, "mean_noise": filled.var(0, ddof=1).sum(-1) / len(runs)}


def evaluate_set(S: EvalSet, labels: list[str]) -> tuple[dict, dict, list, list]:
    """JSON summary, player scores per arm, and rows for the two CSVs."""
    arms, dia = collect_arms(S, labels)
    idx = boot_index(S.n, 2000)
    out, player, skill_rows, score_rows = {"n": S.n, "seeds": S.seeds, "T": S.T, "diamond_missing": dia["missing"]}, {}, [], []
    out["truth_missing_steps"] = int((~np.isfinite(S.truth[:, C.CTX:, 0])).any(-1).sum())
    for o, obj in enumerate(C.OBJECTS):
        truth, guess = S.truth[:, :, o], S.guess[:, :, o]
        sc = {a: score_arm([p[:, :, o] for p in ps], guess, truth, S.seeds) for a, ps in arms.items()}
        g2, hb = sc["average_guess"]["e2"], {}
        first = slice(C.CTX, C.CTX + C.WINDOW)
        early = {a: np.sqrt(r["raw2"][:, first]) for a, r in sc.items()}      # raw distance in steps 4-13, [n, 10]
        out[obj] = {}
        for a, r in sc.items():
            h, hb[a] = horizon(r["e2"], g2), horizon(r["e2"], g2, idx)
            out[obj][a] = {
                "rms_px_4_63": r["rms"].mean(), "raw_rms_px_4_63": r["raw"].mean(), "rms_px_per_run": r["rms_runs"].mean(1),
                "skill_4_63": skill(r["e2"], g2), "raw_skill_4_63": skill(r["raw2"], g2),
                "horizon_step": h, "horizon_ci95": np.percentile(hb[a], [2.5, 97.5]), "horizon_reached_end": h == S.T,
                "raw_error_reaches_guess_at_step": overtaken(r["raw2"], g2),
                # The pooled skill can be near 0 because a few sequences go wrong early while the model is right in most of them
                "steps_4_13": {"median_raw_px": np.nanmedian(early[a]), "sequences_closer_than_the_average_guess":
                               int((np.nanmean(early[a], 1) < np.nanmean(early["average_guess"], 1)).sum())},
                "calibration_factor": [r["b"][:, :, a0].mean() for a0, _ in windows(C.SCORE[1])],
                "variance_ratio": np.median(np.mean(r["motion"], 0)),
                "variance_ratio_per_run": np.median(r["motion"], 1), "loss_4px": lost_summary(r["loss"]),
                "loss_4px_per_run": [lost_summary(x) for x in r["loss"]]}
            for a0, e in windows(S.T):
                bs = 1 - np.nansum(r["e2"][:, a0:e], 1)[idx].sum(1) / np.nansum(g2[:, a0:e], 1)[idx].sum(1)
                skill_rows.append((S.name, obj, a, a0, e, skill(r["e2"], g2, (a0, e)), *np.percentile(bs, [2.5, 97.5]),
                                   skill(r["raw2"], g2, (a0, e))))
            for k in range(len(r["loss"])):
                for i, seed in enumerate(S.seeds):
                    score_rows.append((S.name, obj, a, k, seed, r["rms_runs"][k, i], r["raw_runs"][k, i], r["loss"][k, i], r["motion"][k, i]))
        d = hb["jepa_latent"] - hb["diamond_mean"]
        out[obj]["horizon_difference_jepa_minus_diamond"] = {
            "steps": out[obj]["jepa_latent"]["horizon_step"] - out[obj]["diamond_mean"]["horizon_step"], "ci95": np.percentile(d, [2.5, 97.5])}
        if obj == "player":
            player = sc
    noise, truth = dia["mean_noise"][:, :, 0], S.truth[:, :, 0]
    pos, b = calibrate(arms["diamond_mean"][0][:, :, 0], S.guess[:, :, 0], truth, S.seeds, noise)
    player["diamond_corrected"] = np.sqrt(np.maximum(np.nanmean((sq_err(pos, truth) - b ** 2 * noise)[:, slice(*C.SCORE)], 1), 0))
    return out, player, skill_rows, score_rows


def run_h1(n: int, check_p1: bool) -> dict:
    labels = selected_labels()
    out = {"runs": labels, "alpha": ALPHA, "score": "per-rollout RMS of the calibrated error, steps 4-63, px; lower is better",
           "horizon": f"first step t whose window [t, t+{C.WINDOW}) has calibrated skill < {C.SKILL_MIN}; T if none", "sets": {}}
    player, skills, scores = {}, [], []
    for name in SETS:
        print(f"[h1] scoring {name}", flush=True)
        out["sets"][name], player[name], a, b = evaluate_set(EvalSet(name, n), labels)
        skills, scores = skills + a, scores + b
        if name == "P20":
            got = out["sets"]["P20"]["player"]["diamond_orig"]["loss_4px"]
            ok = got["lost"] == P1_KNOWN["lost"] and got["median_among_lost"] == P1_KNOWN["median"]
            out["p1_known_answer"] = {"expected": P1_KNOWN, "got": got, "ok": ok}
            if check_p1 and not ok:
                raise RuntimeError("DIAMOND's original rollouts should lose the player 20/20 times, median step 45. Check P20's files. "
                                   f"Got {got}")

    test = lambda key, a, b: {s: paired(p[a][key], p[b][key]) for s, p in player.items()}
    vs_d, vs_g = test("rms", "jepa_latent", "diamond_mean"), test("rms", "jepa_latent", "average_guess")
    # DIAMOND's mean of 8 still holds 1/8 of the runs' variance, which counts against it. So the JEPA must also beat it with that part removed.
    vs_c = {s: paired(p["jepa_latent"]["rms"], p["diamond_corrected"]) for s, p in player.items()}
    strict = {s: max(vs_d[s], vs_c[s], key=lambda t: (t["direction"] != "better", t["p"])) for s in SETS}
    out["h1"] = family({s: (strict[s], vs_g[s]) for s in SETS}, "better", H1_TEXT)
    for s in SETS:
        p, h = player[s], out["h1"][s]
        won = lambda t, d="better": t["direction"] == d and t["p"] <= h["level"]
        h["not_shown_without_sampling_noise"] = won(vs_d[s]) and not won(vs_c[s])
        h["significantly_worse_than"] = [who for t, who in ((vs_d[s], "DIAMOND"), (vs_g[s], "the average guess")) if won(t, "worse")]
        h |= {"jepa_vs_diamond_mean": vs_d[s], "jepa_vs_average_guess": vs_g[s],
                         "diamond_mean_vs_average_guess": paired(p["diamond_mean"]["rms"], p["average_guess"]["rms"]),
                         "raw_jepa_vs_diamond_mean": paired(p["jepa_latent"]["raw"], p["diamond_mean"]["raw"]),
                         "raw_jepa_vs_average_guess": paired(p["jepa_latent"]["raw"], p["average_guess"]["raw"]),
                         "jepa_vs_diamond_without_sampling_noise": vs_c[s]}
    out["h1"]["sets_agree"] = all(out["h1"]["P20"][k] == out["h1"]["R20"][k] for k in ("conclusion", "significantly_worse_than"))
    for s in SETS:                               # the caveats belong in the one sentence that gets quoted
        h = out["h1"][s]
        if h["not_shown_without_sampling_noise"]:
            h["conclusion"] += ". It beats the mean of 8 DIAMOND runs, but isn't shown to beat it once the sampling noise left in that mean is removed"
        for t, who in ((vs_d[s], "DIAMOND"), (vs_g[s], "the average guess")):
            if who in h["significantly_worse_than"]:
                h["conclusion"] += f". This contradicts H1: the JEPA is significantly worse than {who} ({t['median_diff']:+.2f} px, p = {t['p']:.2g})"

    if all("jepa_pixel" in p and "jepa_noise" in p for p in player.values()):
        vs_l, vs_n = test("rms", "jepa_pixel", "jepa_latent"), test("rms", "jepa_pixel", "jepa_noise")
        raw_l, raw_n = test("raw", "jepa_pixel", "jepa_latent"), test("raw", "jepa_pixel", "jepa_noise")
        out["h3_tracking"] = family({s: (vs_l[s], vs_n[s]) for s in SETS}, "worse", H3_TEXT)
        for s in SETS:
            out["h3_tracking"][s] |= {"pixel_vs_latent": vs_l[s], "pixel_vs_noise": vs_n[s], "raw_pixel_vs_latent": raw_l[s],
                                      "raw_pixel_vs_noise": raw_n[s]}
    else:
        out["h3_tracking"] = {"not_run": "jepa_pixel or jepa_noise rollouts don't exist for every set"}

    tab = lambda name, rows, cols: write_csv(name, pd.DataFrame(rows, columns=cols))
    tab("tracking_skill.csv", skills, ["set", "object", "arm", "start", "end", "skill", "lo95", "hi95", "raw_skill"])
    tab("tracking_scores.csv", scores, ["set", "object", "arm", "run", "seed", "rms_px", "raw_rms_px", "loss_step_4px", "variance_ratio"])
    io.write_json(paths.results() / "h1.json", jsonable(out))      # last: its existence means everything is there
    return jsonable(out)


def write_csv(name: str, df: pd.DataFrame) -> None:
    with io.atomic(paths.results() / name) as tmp:
        df.to_csv(tmp, index=False, float_format="%.5g")


def jsonable(x):
    """Plain Python numbers and lists; NaN and inf become null, so any JSON reader can open the file."""
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [jsonable(v) for v in x]
    x = x.item() if hasattr(x, "item") else x
    return None if isinstance(x, float) and not np.isfinite(x) else x


def say(t: dict, a: str, b: str, unit: str = " px") -> str:
    lo, hi = t["median_diff_ci95"]
    word = "equal to" if t["direction"] == "equal" else t["direction"] + " than"
    return f"{a} is {word} {b}: median difference {t['median_diff']:+.2f}{unit} [{lo:+.2f}, {hi:+.2f}], p = {t['p']:.2g}, n = {t['n']}"


def num(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def print_h1(o: dict) -> None:
    for s in SETS:
        p, h = o["sets"][s]["player"], o["h1"][s]
        print(f"\n{s}: {h['conclusion']} (Holm p = {h['p_holm']:.2g})")
        print("  " + say(h["jepa_vs_diamond_mean"], "JEPA", "the DIAMOND mean"))
        print("  " + say(h["jepa_vs_average_guess"], "JEPA", "the average guess"))
        print("  " + say(h["jepa_vs_diamond_without_sampling_noise"], "JEPA", "the DIAMOND mean without its leftover sampling noise"))
        for a, r in p.items():
            if "rms_px_4_63" in r:
                lost = r["loss_4px"]
                print(f"  {a:15s} error {r['rms_px_4_63']:5.2f} px (raw {r['raw_rms_px_4_63']:5.2f}), skill {r['skill_4_63']:+.2f}, "
                      f"horizon {r['horizon_step']:3d} [{r['horizon_ci95'][0]:.0f}, {r['horizon_ci95'][1]:.0f}], "
                      f"lost {lost['lost']}/{lost['n']} at median step {lost['median_among_lost']}, variance ratio {num(r['variance_ratio'])}")
        print(f"  DIAMOND's player was missing in {100 * o['sets'][s]['diamond_missing']['player']['share_steps_4_63']:.1f}% of run-steps 4-63")
        if s in o["h3_tracking"]:
            print(f"  H3 (tracking): {o['h3_tracking'][s]['conclusion']} (Holm p = {o['h3_tracking'][s]['p_holm']:.2g})")
    if "not_run" in o["h3_tracking"]:
        print("H3 (tracking): not run")


# ------------------------------------------------------------------------------------------------ selection on VAL
def val_scores(label: str) -> dict:
    """Calibrated player skill of one checkpoint on validation pieces, per policy and averaged over the two policies."""
    real = io.load_rollouts("VAL", "real", "real")
    pred = io.load_rollouts("VAL", "jepa_latent", label, expect=len(real))
    out, better = {}, []
    for pol, pname in enumerate(C.POLICIES):
        rs = [(a, b) for a, b in zip(real, pred) if a.policy == pol]
        if not rs:
            raise FileNotFoundError(f"VAL has no real rollouts of the {pname} policy")
        for a, b in rs:
            if (a.seed, a.t0) != (b.seed, b.t0) or not np.array_equal(a.actions, b.actions):
                raise ValueError(f"VAL/{label}: piece s{b.seed}_t{b.t0} doesn't match the real piece s{a.seed}_t{a.t0}")
        truth, guess, p = (np.stack(x).astype(float) for x in ([a.positions[:, 0] for a, _ in rs], [average_guess(a)[:, 0] for a, _ in rs],
                                                               [b.positions[:, 0] for _, b in rs]))
        if not np.isfinite(p).all():
            raise ValueError(f"VAL/{label}: probe positions contain NaN or inf")
        ep = np.array([a.seed for a, _ in rs])
        e2, g2 = sq_err(calibrate(p, guess, truth, ep)[0], truth), sq_err(guess, truth)
        first = (C.CTX, C.CTX + C.WINDOW)
        out |= {f"skill_{pname}": skill(e2, g2), f"skill_4_13_{pname}": skill(e2, g2, first), f"episodes_{pname}": len(set(ep))}
        for s in np.unique(ep):                  # one number per episode: its pieces aren't independent
            better.append([np.sqrt(np.nanmean(x[ep == s][:, slice(*first)])) for x in (e2, g2)])
    t = paired(*np.array(better).T)
    return {"skill": (out["skill_agent"] + out["skill_random"]) / 2, **out,
            "beats_average_4_13": t["direction"] == "better" and t["p"] <= ALPHA, "p_4_13": t["p"]}


def probe_gates(name: str, step: int) -> dict:
    """PLAN section 9's gates from probes.json: effective rank, and the linear probe of the player on real agent episodes (R2 of the
    worse axis, median distance). They are reported, not used to choose."""
    f = paths.eval_dir(name, step) / "probes.json"
    if not f.exists():
        return {"gates": None, "gates_note": "probes.json missing"}
    d = io.read_json(f)
    rank, p = d["effective_rank"]["entropy"], d["agent"]["linear"]["player"]
    r2, px = min(p["r2"]), p["median_px_err"]
    ok = {"rank": rank >= GATES["rank"], "r2": r2 >= GATES["r2"], "px": px <= GATES["px"]}
    return {"gates": {"effective_rank": rank, "player_r2": r2, "player_median_px_err": px, "ok": ok},
            "gates_note": f"rank {rank:.0f} {'ok' if ok['rank'] else 'LOW'}, player R2 {r2:.2f} {'ok' if ok['r2'] else 'LOW'}, "
                          f"error {px:.2f} px {'ok' if ok['px'] else 'HIGH'}"}


def kept_steps(name: str) -> tuple[set[int], set[int]]:
    """Steps with a kept checkpoint, and steps with VAL rollouts."""
    ck = {int(p.stem[5:]) for p in paths.run_dir(name).glob("step_*.pt")}
    return ck, {s for r, s in map(paths.parse_label, io.list_runs("VAL", "jepa_latent")) if r == name}


def score_runs(expected: list[str], allow_missing: bool) -> tuple[list[dict], list[str]]:
    """A table row per (run, kept step), and what is missing. Refuses unfinished or unscored runs, so a crash can't silently decide the
    choice. Rollouts without a checkpoint belong to a deleted model and don't count."""
    rows, problems = [], []
    for name in expected:
        ck, scored = kept_steps(name)
        if not (paths.run_dir(name) / "DONE").exists():
            problems.append(f"{name}: training isn't finished (no DONE file)")
            continue
        if not ck or ck - scored:
            problems.append(f"{name}: no VAL rollouts for step(s) {sorted(ck - scored)}" if ck else f"{name}: no kept checkpoint")
        if scored - ck:
            print(f"[select] ignored: {name} has VAL rollouts of step(s) {sorted(scored - ck)}, but no such checkpoint", flush=True)
        for step in sorted(scored & ck):
            print(f"[select] {name} step {step}", flush=True)
            rows.append({"run": name, "step": step, "last_kept": step == max(ck), **val_scores(paths.run_label(name, step)),
                         **probe_gates(name, step)})
    for p in problems:
        print(f"[select] MISSING {p}", flush=True)
    if problems and not allow_missing:
        raise SystemExit("refusing to choose with missing runs; finish them, or pass --allow-missing to choose among the rest")
    if not rows:
        raise SystemExit("no validation rollouts to choose from")
    return rows, problems


def pick(options: list[tuple], key) -> tuple[tuple, list]:
    """Best score first; options within 1e-9 of it are ties, settled by `key` (smallest wins)."""
    top = max(o[0] for o in options)
    tied = sorted((o for o in options if top - o[0] < 1e-9), key=key)
    return tied[0], tied


def select_sweep(allow_missing: bool) -> dict:
    expected = [f"sweep_p{p}_l{w}" for p in SWEEP_PATCHES for w in SWEEP_WEIGHTS]
    extra = sorted({p.name for p in paths.run_dir("x").parent.glob("sweep_*")} - set(expected))      # unfinished ones too
    rows, problems = score_runs(expected + extra, allow_missing)
    for r in rows:
        m = re.fullmatch(r"sweep_p(\d+)_l([\d.]+)", r["run"])
        r |= {"patch": int(m[1]), "sigreg_weight": float(m[2])}
    # Compare runs at their last kept step: that is the closest thing to the end of a final run
    options = [(r["skill"], r) for r in rows if r["last_kept"]]
    if not options:
        raise SystemExit("no run has validation rollouts at its last kept step")
    if len({r["step"] for _, r in options}) > 1:
        raise SystemExit("refusing to compare sweep runs of different lengths: " + ", ".join(f"{r['run']} {r['step']}" for _, r in options))
    # A tie goes to the cheaper patch size (8), then to the weight closest to LeWM's default (the smaller one)
    (best, row), tied = pick(options, key=lambda o: (-o[1]["patch"], o[1]["sigreg_weight"]))
    rest = [o[0] for o in options if o[1] is not row]
    return {"patch": row["patch"], "sigreg_weight": row["sigreg_weight"], "run": row["run"], "score": best,
            "margin_to_second": best - max(rest) if rest else None, "ties": [r["run"] for _, r in tied] if len(tied) > 1 else [],
            "missing": sorted(set(expected + extra) - {r["run"] for _, r in options}), "problems": problems,
            "rule": "calibrated player skill, steps 4-63 of VAL, mean of the two policies, at each run's last kept step", "table": rows}


def select_final(allow_missing: bool, wanted: list[str]) -> dict:
    rows, problems = score_runs(sorted(set(wanted)), allow_missing)
    runs = sorted({r["run"] for r in rows})
    by = {s: {r["run"]: r["skill"] for r in rows if r["step"] == s} for s in {r["step"] for r in rows}}
    common = [(float(np.mean([v[k] for k in runs])), s) for s, v in by.items() if len(v) == len(runs)]
    if not common:
        raise SystemExit(f"no step was scored for all of {runs}")
    (best, step), tied = pick(common, key=lambda o: o[1])          # a tie goes to the earlier step
    return {"step": step, "runs": runs, "score": best, "mean_skill_by_step": {s: v for v, s in sorted(common, key=lambda o: o[1])},
            "ties": sorted(s for _, s in tied) if len(tied) > 1 else [], "missing": sorted((set(FINAL_RUNS) | set(wanted)) - set(runs)),
            "problems": problems,
            "rule": "calibrated player skill, steps 4-63 of VAL, mean of the two policies and the seeds; one step for all", "table": rows}


def run_select(stage: str, allow_missing: bool, wanted: list[str]) -> dict:
    out = select_sweep(allow_missing) if stage == "sweep" else select_final(allow_missing, wanted)
    if out["score"] <= 0:
        out["warning"] = "even the best choice doesn't beat the average guess"
    f = paths.results() / ("selection_sweep.json" if stage == "sweep" else "selection.json")
    old = io.read_json(f)["step"] if stage == "final" and f.exists() else out.get("step")
    if old != out.get("step") and any(io.list_runs(s, "jepa_latent") for s in SETS):
        raise SystemExit(f"{f} would change from step {old} to {out['step']}, but P20 or R20 were already scored with the old choice. "
                         "The test sets must not follow a second choice; delete those rollouts by hand if this is really intended.")
    for r in out["table"]:
        print(f"  {r['run']:18s} step {r['step']:6d}  skill {r['skill']:+.3f} "
              f"(agent {r['skill_agent']:+.3f}, random {r['skill_random']:+.3f}); "
              f"steps 4-13: {'beats' if r['beats_average_4_13'] else 'does NOT beat'} the average guess (p = {r['p_4_13']:.2g}); "
              f"{r['gates_note']}")
    if "warning" in out:
        print(f"  WARNING: {out['warning']}")
    if out["ties"]:
        print(f"  tie between {out['ties']}")
    print("chosen: " + (f"patch {out['patch']}, SIGReg weight {out['sigreg_weight']:g}" if stage == "sweep" else f"step {out['step']} for {out['runs']}"))
    io.write_json(f, jsonable(out))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tracking_eval")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select", help="choose patch and SIGReg weight (sweep) or the step (final) on validation rollouts")
    s.add_argument("--stage", choices=("sweep", "final"), required=True)
    s.add_argument("--allow-missing", action="store_true", help="choose among the finished runs only; the missing ones are recorded")
    s.add_argument("--runs", nargs="+", default=list(FINAL_RUNS), help="final stage: the runs to choose for (default: all three seeds)")
    h = sub.add_parser("h1", help="score P20 and R20")
    add_eval_args(h)
    s.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    target = paths.results() / ("h1.json" if a.cmd == "h1" else "selection_sweep.json" if a.stage == "sweep" else "selection.json")
    if target.exists() and not a.force:
        print(f"{target} exists; use --force to redo it")
        return 0
    if a.cmd == "h1":
        print_h1(run_h1(a.n, not a.no_p1_check))
    else:
        run_select(a.stage, a.allow_missing, a.runs)
    return 0


def add_eval_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--n", type=int, default=20, help="sequences per set; anything else on disk is an error")
    p.add_argument("--no-p1-check", action="store_true", help="for synthetic data: don't require Project 1's published DIAMOND numbers")
    p.add_argument("--force", action="store_true")


if __name__ == "__main__":
    sys.exit(main())
