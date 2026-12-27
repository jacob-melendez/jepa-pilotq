"""H2 (do decoded JEPA rollouts keep more high-band power than DIAMOND's?), band order in correlation, and the spectral half of H3.

Spectra, bands and the departure rule are Project 1's. The decoder's own blur is cancelled frame by frame: every score is a difference of
log10 band power between a predicted frame and the real frame seen through the same decoder. A level, not a slope, is scored, because a
picture that never changes has a perfect slope.

    python -m jepa_pilot.spectral_eval        P20 and R20 -> results/h2.json, results/spectral_*.csv
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd
from spectral_forensics.early_warning import PERSIST, crossing_step
from spectral_forensics.spectra import BANDS, EPS, band_limited_corr_all, radial_power, to_luma

from . import constants as C
from . import io, paths
from .tracking_eval import (ALPHA, H3_TEXT, SETS, EvalSet, add_eval_args, family, jsonable, motion_level, num, paired, say, selected_labels,
                            write_csv)

NAMES = tuple(BANDS)                             # low, mid, high
HIGH = NAMES.index("high")
THETA, ROLL, OFFSETS = 0.5, 21, (1, 7)           # Project 1's chance calibration: threshold, smoothing, episode pairs
P1_DEPARTURES = {"low": 19.5, "mid": 12.5, "high": 10.5}       # what it gives on DIAMOND's original rollouts
LATE = 50                                        # "late in the rollout" = the last 50 steps
MIN_FADE = 0.25                                  # condition 2: share of DIAMOND's raw late fade (in log10) that must survive E and D
MIN_MOTION = 0.5                                 # condition 3: predicted / true position variance inside 50-step windows (motion_level)
FALL = -0.1                                      # a band "falls" if it is significantly below 0 and loses over 20% of its power


# ------------------------------------------------------------------------------------------------ per-frame measurements
def log_power(frames) -> np.ndarray:
    """log10 power per band, [T, 3]."""
    P = radial_power(frames)
    return np.log10(np.stack([P[:, a:b].sum(1) for a, b in BANDS.values()], 1) + EPS)


def corr_error(a, b) -> np.ndarray:
    """1 - band-limited correlation of two videos, [T, 3]. NaN where a frame is constant."""
    c = band_limited_corr_all(to_luma(a), to_luma(b))
    return 1 - np.stack([c[n] for n in NAMES], 1)


def moving_corr(a, b, background) -> np.ndarray:
    """Band-limited correlation of two videos [T, 3] after subtracting one still frame [H, W, 3] from both. Without that, the static ring and
    crowd alone correlate 0.84 in the high band, and an unrelated game 0.71. NaN where nothing is left."""
    still = to_luma(background)
    c = band_limited_corr_all(to_luma(a) - still, to_luma(b) - still)
    return np.stack([c[n] for n in NAMES], 1)


def chance_pairs(n: int) -> list[tuple[int, int]]:
    return [(i, (i + o) % n) for o in OFFSETS for i in range(n) if (i + o) % n != i]


def chance_curve(err) -> np.ndarray:
    """Error between unrelated episodes [pairs, T, 3] -> smoothed chance level [T, 3], exactly as Project 1's 04_figures_core.py."""
    med = pd.DataFrame(np.nanmedian(err, 0)).rolling(ROLL, center=True, min_periods=1).median()
    return med.clip(lower=med.where(med > 0).median() * 0.05, axis=1).to_numpy()


def departures(err, chance) -> np.ndarray:
    """First step where the error exceeds half its chance level for 5 steps in a row: [n, T, 3] -> [n, 3], NaN = never."""
    return np.array([[crossing_step(e[:, b], 0.0, 1.0, +1, k=THETA, persist=PERSIST, start=C.CTX) for b in range(len(NAMES))]
                     for e in err / chance])


def nearest_frames(pred, real) -> np.ndarray:
    """For each predicted step, the real step of the same episode whose two boxers are closest (squared distances summed). [T, 2, 2] each."""
    return ((pred[:, None] - real[None]) ** 2).sum((2, 3)).argmin(1)


# ------------------------------------------------------------------------------------------------ one set
def mean_score(x) -> np.ndarray:
    """[..., T, 3] -> mean over steps 4 to the end."""
    return x[..., C.CTX:, :].mean(-2)


def measure(S: EvalSet, labels: list[str]) -> dict:
    """All curves of one set. Scores and errors are [k, n, T, 3] with k = JEPA seeds (each with its own decoder); raw DIAMOND has k = 1."""
    real = [r.frames for r in S.real]
    lp_real = np.stack([log_power(f) for f in real])
    still = np.median(np.concatenate([f[::10] for f in real]), 0).round().astype(np.uint8)
    score, err, chance = {}, {}, {}
    out = {"score": score, "err": err, "chance": chance, "keep": [], "decoded_corr": [], "ruler_runs": None}

    dia = [r for r in io.list_runs(S.name, "diamond") if r != "orig"]
    main = ["orig"] if S.name == "P20" else dia                # R20 has no original rollouts: average the 8 runs
    if not main:
        raise FileNotFoundError(f"{S.name}/diamond has no rollouts")
    raw = {}
    for run in dict.fromkeys(main + dia):
        g = [r.frames for r in S.load("diamond", run)]
        raw[run] = np.stack([log_power(f) for f in g]) - lp_real
        if run == main[0]:                                     # band order needs one sample, not a mean of 8
            err["diamond_raw"] = np.stack([corr_error(a, b) for a, b in zip(g, real)])[None]
    chance["diamond_raw"] = chance_curve(np.stack([corr_error(real[j], real[i]) for i, j in chance_pairs(S.n)]))[None]
    score["diamond_raw"] = np.mean([raw[r] for r in main], 0)[None]
    if dia:
        score["diamond_raw_r0_r7"] = np.mean([raw[r] for r in dia], 0)[None]

    acc: dict[str, list] = {}
    add = lambda kind, arm, x: acc.setdefault((kind, arm), []).append(x)
    for label in labels:
        print(f"[h2] {S.name} {label}", flush=True)
        dec_r = S.load("jepa_real", label)
        dec, dec_pos = [r.frames for r in dec_r], [r.positions for r in dec_r]
        lp_dec = np.stack([log_power(f) for f in dec])
        lin = lambda lp: (10 ** lp[:, C.CTX:, HIGH]).sum(1)    # total high-band power per sequence
        out["keep"].append(np.median(lin(lp_dec) / lin(lp_real)))
        out["decoded_corr"].append(np.nanmedian(np.stack([moving_corr(a, b, still)[C.CTX:] for a, b in zip(dec, real)]), axis=(0, 1)))
        add("chance", "ruler", chance_curve(np.stack([corr_error(dec[j], dec[i]) for i, j in chance_pairs(S.n)])))
        lat = S.load("jepa_latent", label)
        near = [d[nearest_frames(r.positions, p)] for r, d, p in zip(lat, dec, dec_pos)]
        for arm, vids in {"jepa_latent": [r.frames for r in lat], "misplaced_control": near}.items():
            add("score", arm, np.stack([log_power(f) for f in vids]) - lp_dec)
            add("err", arm, np.stack([corr_error(a, b) for a, b in zip(vids, dec)]))
        for arm in ("jepa_pixel", "jepa_oncetrip", "jepa_noise", "ruler_frozen", "ruler_average"):
            if arm.startswith("ruler") or S.has(arm):          # the baselines are required, H3's rollouts may have been cut
                add("score", arm, np.stack([log_power(r.frames) for r in S.load(arm, label)]) - lp_dec)
        done = [r.split("+")[1] for r in io.list_runs(S.name, "diamond_ruler") if r.startswith(label + "+")]
        runs = [r for r in done if r != "orig"]
        if out["ruler_runs"] not in (None, runs):
            raise ValueError(f"{S.name}: decoders were given different DIAMOND runs: {out['ruler_runs']} and {runs}")
        out["ruler_runs"] = runs
        use = ["orig"] if S.name == "P20" else runs
        if not use:
            raise FileNotFoundError(f"{S.name}/diamond_ruler has no runs for {label}")
        ruler = {}
        for run in dict.fromkeys(use + runs):
            g = [r.frames for r in S.load("diamond_ruler", f"{label}+{run}")]
            ruler[run] = np.stack([log_power(f) for f in g]) - lp_dec
            if run == use[0]:
                add("err", "diamond_ruler", np.stack([corr_error(a, b) for a, b in zip(g, dec)]))
        add("score", "diamond_ruler", np.mean([ruler[r] for r in use], 0))
        if runs:
            add("score", "diamond_ruler_r0_r7", np.mean([ruler[r] for r in runs], 0))
    for (kind, arm), x in acc.items():
        out[kind][arm] = np.stack(x)
    for arm in ("jepa_latent", "misplaced_control", "diamond_ruler"):
        chance[arm] = chance["ruler"]
    del chance["ruler"]
    pos = [np.stack([r.positions[:, 0] for r in S.load("jepa_latent", l)]).astype(float) for l in labels]
    out["motion"] = [float(np.min(np.median(motion_level(p, S.truth[:, :, 0]), 0))) for p in pos]
    return out


def rises(x) -> bool:
    """Has this arm [n, T, 3] significantly more high-band power than the reference, over the whole rollout or its last 50 steps? That is
    texture the model added, not detail it kept."""
    for part in (x[:, C.CTX:, HIGH], x[:, -LATE:, HIGH]):
        t = paired(part.mean(1), np.zeros(len(x)), "higher")
        if t["direction"] == "better" and t["p"] <= ALPHA and t["median_diff"] > -FALL:
            return True
    return False


def conditions(M: dict, labels: list[str]) -> dict:
    """PLAN section 4's four conditions, each checked for every seed's own decoder and rollouts. One failure makes H2 untestable."""
    raw_late = M["score"]["diamond_raw"][0, :, -LATE:, HIGH].mean(1)
    raw_test, fade = paired(raw_late, 0 * raw_late, "higher"), []
    for x in M["score"]["diamond_ruler"]:
        late = x[:, -LATE:, HIGH].mean(1)
        t = paired(late, 0 * late, "higher")
        share = np.median(late) / np.median(raw_late) if np.median(raw_late) < 0 else 0.0
        fade.append({"late_high_log10": np.median(late), "share_of_raw_fade": share, "p_below_0": t["p"],
                     "ok": bool(t["direction"] == "worse" and t["p"] <= ALPHA and share >= MIN_FADE)})
    raw_ok = raw_test["direction"] == "worse" and raw_test["p"] <= ALPHA
    corr = [x[HIGH] for x in M["decoded_corr"]]
    added = [rises(x) for x in M["score"]["jepa_latent"]]
    c = {"decoder_keeps_high_band": {"value": dict(zip(labels, M["keep"])), "minimum": C.MIN_HIGH_POWER,
                                     "correlation": dict(zip(labels, corr)), "minimum_correlation": C.MIN_HIGH_CORR,
                                     "ok": bool(np.min(M["keep"]) >= C.MIN_HIGH_POWER and np.min(corr) >= C.MIN_HIGH_CORR)},
         "diamond_fade_visible": {"raw_late_high_log10": np.median(raw_late), "raw_fade_significant": raw_ok, "minimum_share": MIN_FADE,
                                  "value": dict(zip(labels, fade)), "ok": raw_ok and all(f["ok"] for f in fade)},
         "predicted_player_moves": {"value": dict(zip(labels, M["motion"])), "minimum": MIN_MOTION, "ok": bool(np.min(M["motion"]) >= MIN_MOTION)},
         "no_added_texture": {"value": dict(zip(labels, added)), "ok": not any(added)}}
    return {**c, "all_ok": all(x["ok"] for x in c.values())}


def power_row(per_seq, moves: bool) -> dict:
    """PLAN section 4's power table for one arm. per_seq [n, 3]: mean score per sequence and band."""
    t = {b: paired(per_seq[:, i], 0 * per_seq[:, i], "higher") for i, b in enumerate(NAMES)}
    falls = {b: t[b]["direction"] == "worse" and t[b]["p"] <= ALPHA and t[b]["median_diff"] < FALL for b in NAMES}
    hl = paired(per_seq[:, HIGH], per_seq[:, 0], "higher")
    if falls["high"] and hl["direction"] == "worse" and hl["p"] <= ALPHA and hl["median_diff"] < FALL:
        text = "High falls more than low: fine detail is lost"
    elif all(falls.values()):
        text = "All bands fall together: the sprite fades"
    elif any(falls.values()):
        text = "Mixed: some bands fall, but not the high band more than the low one"
    elif t["high"]["median_diff"] > -FALL and t["high"]["p"] <= ALPHA:
        text = "High-band power rises above the reference: artefacts, not detail"
    else:
        text = "Power holds and the player moves: no loss of detail (it may still be misplaced)" if moves else \
            "Power holds but the player is static: no conclusion"
    return {"median_log10": {b: t[b]["median_a"] for b in NAMES}, "falls": falls, "p_vs_0": {b: t[b]["p"] for b in NAMES}, "high_vs_low": hl,
            "conclusion": text}


def band_order(M: dict, T: int) -> dict:
    """Departure steps per band. A band that never departs counts as T. Seeds are averaged per sequence before testing."""
    out, gap = {}, {}
    for arm in ("jepa_latent", "misplaced_control", "diamond_ruler", "diamond_raw"):
        dep = np.stack([departures(e, c) for e, c in zip(M["err"][arm], M["chance"][arm])])        # [k, n, 3]
        never, dep = np.isnan(dep), np.where(np.isnan(dep), T, dep)
        d = dep.mean(0)
        gap[arm] = d[:, 0] - d[:, HIGH]
        out[arm] = {"median_departure": dict(zip(NAMES, np.median(d, 0))), "never_departs": dict(zip(NAMES, never.sum((0, 1)).tolist())),
                    "n_rollouts": int(never[..., 0].size), "high_before_low": paired(d[:, HIGH], d[:, 0]), "per_sequence": d}
    t = paired(gap["jepa_latent"], gap["misplaced_control"], "higher")
    first = out["jepa_latent"]["high_before_low"]
    if first["direction"] != "better" or first["p"] > ALPHA:
        text = "The high band doesn't clearly depart before the low band"
    elif t["direction"] == "better" and t["p"] <= ALPHA:
        text = "The high band departs first, by more than misplaced boxers explain"
    else:
        text = "The high band departs first, but no more than misplaced boxers explain"
    return {**out, "lead_vs_misplaced_control": t, "conclusion": text + ". Correlation alone can't show lost detail."}


def size_note(*tests: dict) -> str:
    """A tiny difference can be significant when paired sequences are nearly identical; say so next to the verdict."""
    small = any(abs(t["median_diff"]) < -FALL for t in tests)
    return " (a small effect: the median difference is under 0.1 log10, about 20% of the power)" if small else ""


def evaluate_set(S: EvalSet, labels: list[str]) -> tuple[dict, dict, list, list, list]:
    M = measure(S, labels)
    seq = {a: mean_score(x).mean(0) for a, x in M["score"].items()}                                # [n, 3], seeds averaged per sequence
    high = {a: x[:, HIGH] for a, x in seq.items()}
    cond = conditions(M, labels)
    main = paired(high["jepa_latent"], high["diamond_ruler"], "higher")
    sig = main["p"] <= ALPHA
    if not cond["all_ok"]:
        verdict = "not testable: " + ", ".join(k for k, c in cond.items() if k != "all_ok" and not c["ok"]) + " failed"
    else:
        verdict = {(True, "better"): "supported: decoded JEPA rollouts keep more high-band power than DIAMOND's",
                   (True, "worse"): "contradicted: decoded JEPA rollouts keep less high-band power than DIAMOND's"}.get(
                       (sig, main["direction"]), "not supported: no significant difference (this isn't proof that they are equal)")
    if cond["all_ok"] and sig:
        verdict += size_note(main)
    out = {"n": S.n, "T": S.T, "verdict": verdict, "supported": bool(cond["all_ok"] and sig and main["direction"] == "better"), "conditions": cond,
           "jepa_vs_diamond_same_ruler": main, "jepa_vs_diamond_raw": paired(high["jepa_latent"], high["diamond_raw"], "higher"),
           "jepa_vs_frozen": paired(high["jepa_latent"], high["ruler_frozen"], "higher"),
           "jepa_vs_average_frame": paired(high["jepa_latent"], high["ruler_average"], "higher"),
           "diamond_ruler_runs": M["ruler_runs"], "median_score_log10": {a: dict(zip(NAMES, np.median(x, 0))) for a, x in seq.items()},
           "median_late_score_log10": {a: dict(zip(NAMES, np.median(x[:, :, -LATE:].mean((0, 2)), 0))) for a, x in M["score"].items()},
           "power_table": {a: power_row(x, cond["predicted_player_moves"]["ok"] if a.startswith(("jepa", "misplaced")) else a.startswith("diamond"))
                           for a, x in seq.items()},
           "decoded_real_vs_real_correlation": {l: dict(zip(NAMES, c)) for l, c in zip(labels, M["decoded_corr"])},
           "band_order": band_order(M, S.T)}
    if blind := [k for k in ("decoder_keeps_high_band", "diamond_fade_visible") if not cond[k]["ok"]]:
        # Everything but raw DIAMOND is seen only through a decoder that failed its own test: keep the numbers, drop the sentences
        for r in [out["band_order"], *(x for a, x in out["power_table"].items() if not a.startswith("diamond_raw"))]:
            r["conclusion"] = f"Not testable ({', '.join(blind)} failed)"
    out["arms_with_added_texture"] = [a for a in ("jepa_latent", "jepa_pixel", "jepa_noise") if any(map(rises, M["score"].get(a, ())))]
    if "diamond_ruler_r0_r7" in high:
        out["jepa_vs_diamond_same_ruler_r0_r7"] = paired(high["jepa_latent"], high["diamond_ruler_r0_r7"], "higher")

    # CSVs: power in 10-step windows, correlation error at every step, and one row per sequence
    q = lambda x: np.nanpercentile(x, [50, 25, 75], axis=0)
    power = [(S.name, a, b, t, min(t + C.WINDOW, S.T), *q(x[:, :, t:t + C.WINDOW, i].mean((0, 2))))
             for a, x in M["score"].items() for i, b in enumerate(NAMES) for t in range(C.CTX, S.T, C.WINDOW)]
    corr = []
    for a, e in M["err"].items():
        u = q((e / M["chance"][a][:, None]).mean(0))
        corr += [(S.name, a, b, t, *u[:, t, i]) for i, b in enumerate(NAMES) for t in range(S.T)]
    order = out["band_order"]
    scores = [(S.name, a, seed, *x[i], *(order[a]["per_sequence"][i] if a in order else [np.nan] * 3))
              for a, x in seq.items() for i, seed in enumerate(S.seeds)]
    return out, high, power, corr, scores


def run_h2(n: int, check_p1: bool) -> dict:
    labels = selected_labels()
    out = {"runs": labels, "alpha": ALPHA, "primary": "P20: mean high-band score over steps 4 to the end, per rollout, JEPA vs DIAMOND on the same "
           "ruler; log10 units, higher keeps more power", "bands": {k: list(v) for k, v in BANDS.items()}, "sets": {}}
    high, power, corr, scores = {}, [], [], []
    for name in SETS:
        out["sets"][name], high[name], a, b, c = evaluate_set(EvalSet(name, n), labels)
        power, corr, scores = power + a, corr + b, scores + c
        if name == "P20":
            got = out["sets"]["P20"]["band_order"]["diamond_raw"]["median_departure"]
            ok = all(got[b] == P1_DEPARTURES[b] for b in NAMES)
            out["p1_known_answer"] = {"expected": P1_DEPARTURES, "got": got, "ok": ok}
            if check_p1 and not ok:
                raise RuntimeError(f"DIAMOND's original rollouts should depart at {P1_DEPARTURES}; got {got}. Check P20's files.")

    if all("jepa_pixel" in h and "jepa_noise" in h for h in high.values()):
        vs = {s: tuple(paired(h["jepa_pixel"], h[other], "higher") for other in ("jepa_latent", "jepa_noise")) for s, h in high.items()}
        out["h3_spectral"] = family(vs, "worse", H3_TEXT)
        for s, (l, z) in vs.items():
            r = out["h3_spectral"][s]
            r |= {"pixel_vs_latent": l, "pixel_vs_noise": z, "conclusion": r["conclusion"] + (size_note(l, z) if r["supported"] else "")}
            if not out["sets"][s]["conditions"]["decoder_keeps_high_band"]["ok"]:
                r |= {"supported": False, "conclusion": "Not testable: the decoder doesn't keep the high band"}
            elif added := {"jepa_latent", "jepa_noise"} & set(out["sets"][s]["arms_with_added_texture"]):     # more texture isn't better
                r |= {"supported": False, "conclusion": f"Not testable: {' and '.join(sorted(added))} gain high-band power (artefacts)"}
    else:
        out["h3_spectral"] = {"not_run": "jepa_pixel or jepa_noise rollouts don't exist for every set"}

    tab = lambda name, rows, cols: write_csv(name, pd.DataFrame(rows, columns=cols))
    tab("spectral_power.csv", power, ["set", "arm", "band", "start", "end", "log10_ratio", "q25", "q75"])
    tab("spectral_corr.csv", corr, ["set", "arm", "band", "t", "error_over_chance", "q25", "q75"])
    tab("spectral_scores.csv", scores, ["set", "arm", "seed", *NAMES, *(f"departure_{b}" for b in NAMES)])
    io.write_json(paths.results() / "h2.json", jsonable(out))
    return jsonable(out)


def print_h2(o: dict) -> None:
    for s in SETS:
        r = o["sets"][s]
        c = r["conditions"]
        print(f"\n{s}{' (primary)' if s == 'P20' else ' (secondary)'}: H2 {r['verdict']}")
        print("  " + say(r["jepa_vs_diamond_same_ruler"], "JEPA's high-band score", "DIAMOND's", " log10"))
        worst = lambda d: None if None in d.values() else min(d.values())
        keep, moves = (worst(c[k]["value"]) for k in ("decoder_keeps_high_band", "predicted_player_moves"))
        fade = min(f["share_of_raw_fade"] for f in c["diamond_fade_visible"]["value"].values())
        corr = worst(c["decoder_keeps_high_band"]["correlation"])
        print(f"  worst seed: the decoder keeps {100 * keep:.0f}% of the high band (needs {100 * C.MIN_HIGH_POWER:.0f}%), correlation {num(corr)} (needs "
              f"{C.MIN_HIGH_CORR}); {100 * fade:.0f}% of DIAMOND's fade shows through it (needs {100 * MIN_FADE:.0f}%); "
              f"the predicted player moves {num(moves)} times as much as the real one (needs {MIN_MOTION}); "
              f"added texture: {'yes' if any(c['no_added_texture']['value'].values()) else 'no'}")
        for a, x in r["power_table"].items():
            m = x["median_log10"]
            print(f"  {a:20s} low {m['low']:+.2f}  mid {m['mid']:+.2f}  high {m['high']:+.2f}   {x['conclusion']}")
        for a in ("jepa_latent", "misplaced_control", "diamond_ruler", "diamond_raw"):
            print(f"  departure step, {a:18s}" + "".join(f"  {b} {v:.1f}" for b, v in r["band_order"][a]["median_departure"].items()))
        print(f"  {r['band_order']['conclusion']}")
        if s in o["h3_spectral"]:
            print(f"  H3 (spectral): {o['h3_spectral'][s]['conclusion']} (Holm p = {o['h3_spectral'][s]['p_holm']:.2g})")
    if "not_run" in o["h3_spectral"]:
        print("H3 (spectral): not run")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="spectral_eval")
    add_eval_args(ap)
    a = ap.parse_args(argv)
    target = paths.results() / "h2.json"
    if target.exists() and not a.force:
        print(f"{target} exists; use --force to redo it")
        return 0
    print_h2(run_h2(a.n, not a.no_p1_check))
    return 0


if __name__ == "__main__":
    sys.exit(main())
