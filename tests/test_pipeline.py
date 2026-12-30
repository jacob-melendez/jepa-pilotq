"""Every stage after the data, one after the other, through the real commands: tiny model, fake Boxing. Checks that the parts fit together."""
import csv

import pytest

from jepa_pilot import constants as C
from jepa_pilot import decoder, figures, io, paths, probes, rollout, spectral_eval, synthetic, tracking_eval, train

pytestmark = pytest.mark.slow
RUNS = tuple(f"r{k}" for k in range(C.N_DIAMOND_RUNS))


def ok(main, *args):
    assert main([str(a) for a in args]) == 0, args


def fit_and_validate(run, *sets):
    ok(train.main, "--config", paths.REPO / "configs/tiny.toml", "--run", run, "--set", *sets)
    ok(probes.main, "--run", run)
    ok(rollout.main, "--run", run, "--set", "VAL")


def test_training_to_figure(workdir, monkeypatch):
    synthetic.make_dataset(paths.dataset(), n_train=3, n_val=2, ep_len=80)
    synthetic.make_baseline(paths.baseline())
    synthetic.make_eval_set("P20", runs=("orig", *RUNS))
    synthetic.make_eval_set("R20", runs=RUNS)

    monkeypatch.setattr(decoder, "WIDTH", (16, 16, 16, 8, 8))
    monkeypatch.setattr(decoder, "BATCH", 16)
    monkeypatch.setattr(tracking_eval, "SWEEP_PATCHES", (16, 8))
    monkeypatch.setattr(tracking_eval, "SWEEP_WEIGHTS", ("0.09",))
    for p in (16, 8):
        fit_and_validate(f"sweep_p{p}_l0.09", f"model.patch={p}", "train.sigreg_weight=0.09")
    ok(tracking_eval.main, "select", "--stage", "sweep")
    sweep = io.read_json(paths.results() / "selection_sweep.json")
    assert sweep["patch"] in (16, 8) and all(r["gates"] for r in sweep["table"])       # probes.json was understood

    for s in range(3):
        fit_and_validate(f"final_s{s}", f"train.seed={s}", f"model.patch={sweep['patch']}", f"train.sigreg_weight={sweep['sigreg_weight']}")
    with pytest.raises(SystemExit, match="refusing"):
        rollout.main(["--run", "final_s0", "--step", "40", "--set", "P20", "--sequences", "6"])
    ok(tracking_eval.main, "select", "--stage", "final")
    sel = io.read_json(paths.results() / "selection.json")
    assert sel["runs"] == ["final_s0", "final_s1", "final_s2"] and sel["step"] in (20, 40)

    for run in sel["runs"]:
        ok(decoder.main, "--run", run, "--step", sel["step"], "--train-steps", 3)
        ok(rollout.main, "--run", run, "--step", sel["step"], "--set", "P20", "R20", "--sequences", 6)
    ok(tracking_eval.main, "h1", "--n", 6, "--no-p1-check")
    ok(spectral_eval.main, "--n", 6, "--no-p1-check")
    ok(figures.main)

    h1, h2 = (io.read_json(paths.results() / f) for f in ("h1.json", "h2.json"))
    for s in ("P20", "R20"):
        assert h1["h1"][s]["conclusion"] and h1["h3_tracking"][s]["conclusion"] and h2["sets"][s]["verdict"] and h2["h3_spectral"][s]["conclusion"]
        assert h2["sets"][s]["diamond_ruler_runs"] == list(RUNS)
        assert not h2["sets"][s]["conditions"]["decoder_keeps_high_band"]["ok"]        # 3 decoder steps can't draw boxers, and that is noticed
    with open(paths.results() / "tracking_scores.csv") as f:
        arms = {r["arm"] for r in csv.DictReader(f)}
    assert {"jepa_latent", "jepa_pixel", "jepa_oncetrip", "jepa_noise", "jepa_real", "diamond_mean", "average_guess"} <= arms
    for f in ("figure.png", "figure.pdf", "rollout.gif"):
        assert (paths.results() / f).stat().st_size > 1000, f
