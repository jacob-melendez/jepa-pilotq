from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import torch

from jepa_pilot import constants as C
from jepa_pilot import io, paths, synthetic
from jepa_pilot.linear import LinearProbe, fit_linear_probe, probe_scores
from jepa_pilot.model import build_model, encode_frames, load_model, save_checkpoint

CONFIGS = Path(__file__).parents[1] / "configs"


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    return build_model(io.load_config(CONFIGS / "tiny.toml")).eval()


def test_seed_ranges_never_overlap():
    for a, b in combinations([*C.SEEDS.values(), C.RQ3_SEEDS], 2):
        assert not set(a) & set(b)


def test_config_overrides():
    c = io.load_config(CONFIGS / "tiny.toml", ["train.sigreg_weight=3", "model.patch=4", "train.amp=none"])
    assert c["train"]["sigreg_weight"] == 3.0 and isinstance(c["train"]["sigreg_weight"], float)
    assert c["model"]["patch"] == 4 and c["train"]["amp"] == "none" and c["train"]["clip"] == 1.0
    with pytest.raises(KeyError):
        io.load_config(CONFIGS / "tiny.toml", ["train.sigreg=3"])


def test_full_size_model_matches_lewm():
    m = build_model(io.load_config(CONFIGS / "base.toml"))
    assert 17e6 < sum(p.numel() for p in m.parameters()) < 19e6
    x = torch.randint(0, 256, (2, 5, 64, 64, 3), dtype=torch.uint8)
    out = m.losses(x, torch.randint(0, 18, (2, 5)))
    assert out["emb"].shape == (2, 5, 192) and torch.isfinite(out["pred"] + out["sigreg"])


def test_checkpoint_roundtrip(tiny, tmp_path):
    save_checkpoint(tmp_path / "a.pt", tiny, step=7)
    m = load_model(tmp_path / "a.pt")
    x = np.random.default_rng(0).integers(0, 256, (3, 64, 64, 3), dtype=np.uint8)
    assert m.step == 7 and not m.training
    np.testing.assert_allclose(encode_frames(m, x), encode_frames(tiny, x))
    np.testing.assert_allclose(encode_frames(m, x)[:1], encode_frames(m, x[:1]), atol=1e-5)  # no batch mixing


def test_rollout_uses_actions_from_the_right_step(tiny):
    """Changing actions[t] first changes latent t+1, and the rollout agrees with LeWM's own rollout."""
    # AdaLN starts at zero, which would make an untrained model ignore actions
    for b in tiny.jepa.predictor.transformer.layers:
        torch.nn.init.normal_(b.adaLN_modulation[-1].weight, std=0.02)
    z, a = torch.randn(1, 4, 192), torch.randint(0, 18, (1, 20))
    base = tiny.rollout(z, a)
    assert base.shape == (1, 20, 192) and torch.equal(base[:, :4], z)
    for t in (3, 10):
        b = a.clone()
        b[0, t] = (b[0, t] + 1) % 18
        changed = (tiny.rollout(z, b) != base).any(-1)[0]
        assert not changed[:t + 1].any() and changed[t + 1]
    x = torch.randint(0, 256, (1, 4, 64, 64, 3), dtype=torch.uint8)
    onehot = torch.nn.functional.one_hot(a, 18).float()
    up = tiny.jepa.rollout({"pixels": tiny._pixels(x)[:, None]}, onehot[:, None, :19], history_size=4)["predicted_emb"][:, 0]
    ours = tiny.rollout(torch.stack([tiny.encode(x[:, i]) for i in range(4)], 1), a)
    torch.testing.assert_close(up, ours, atol=1e-4, rtol=1e-4)


def test_feedback_changes_input_not_output(tiny):
    z, a = torch.randn(1, 4, 192), torch.randint(0, 18, (1, 8))
    base, fed = tiny.rollout(z, a), tiny.rollout(z, a, feedback=lambda p, t: p + 1)
    assert torch.equal(base[:, 4], fed[:, 4]) and not torch.allclose(base[:, 5], fed[:, 5])


def test_linear_probe():
    rng = np.random.default_rng(0)
    Z = rng.normal(size=(2000, 20)) * rng.uniform(0.01, 10, 20)
    y = Z @ rng.normal(size=(20, 2)) + 3
    yn = y.copy()
    yn[::5, 0] = np.nan
    p = fit_linear_probe(Z, yn)
    assert min(probe_scores(y, p(Z))["r2"]) > 0.999


def test_dataset_and_rollouts(workdir):
    synthetic.make_dataset(paths.dataset(), n_train=2, n_val=1, ep_len=30)
    d = io.read_dataset()
    assert len(d.pixels) == 180 and d.labels.shape == (180, len(C.LABELS))
    assert len(d.frames(C.TRAIN, C.AGENT)) == 60 and len(d.windows(5, C.VAL)) == 2 * 26
    trk = d.labels[:, C.TRK_COLUMNS[:2]]
    assert np.nanmax(np.abs(trk - d.labels[:, :2])) < 2   # the tracker sees the synthetic player (a box edge adds up to 1 px)
    synthetic.make_eval_set("P20", n=2, T=20)
    r = io.load_rollouts("P20", "diamond", "orig", expect=2)
    assert [x.seed for x in r] == [1000, 1001] and r[0].frames.shape == (20, 64, 64, 3)
    assert np.allclose(r[0].positions[:4], io.load_rollouts("P20", "real", "real")[0].positions[:4], equal_nan=True)
    with pytest.raises(FileNotFoundError):
        io.load_rollouts("P20", "diamond", "orig", expect=3)


def test_atomic_leaves_nothing_behind(tmp_path):
    with pytest.raises(RuntimeError), io.atomic(tmp_path / "x.txt") as tmp:
        tmp.write_text("half")
        raise RuntimeError
    assert not list(tmp_path.iterdir())


def test_vendored_code_is_unchanged():
    import hashlib
    d = Path(__file__).parents[1] / "jepa_pilot" / "vendor" / "lewm"
    got = {f: hashlib.sha256((d / f).read_bytes()).hexdigest()[:16] for f in ("jepa.py", "module.py")}
    assert got == EXPECTED


EXPECTED = {"jepa.py": "41bad7fd21e0f14a", "module.py": "0b258a9e8dc24c29"}
