"""Latent -> frame decoder for one frozen checkpoint, and how much of a real frame survives E followed by D.

    python -m jepa_pilot.decoder --run NAME --step S

Writes eval/<step>/decoder.pt (weights, plus the covariance of round-trip errors that rollout.py's noise arm needs) and then decoder.json.
Training resumes from eval/<step>/decoder_last.pt. Exit code 85 means "saved, run me again".
"""
from __future__ import annotations

import argparse
import math
import signal
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import constants as C
from . import io, paths
from .model import WorldModel, encode_frames, load_model

STEPS, BATCH, LR = 20_000, 256, 1e-3   # about 50 passes over 100k frames
WIDTH = (256, 256, 192, 96, 48)        # channels at 4, 8, 16, 32 and 64 pixels
SAVE_SECONDS = 600
MOVING_LEVELS = 20       # a pixel "moves" if a colour channel is more than this (of 255) away from the median training frame
MOVING_WEIGHT = 20.0     # at the start of training, see train()
EVAL_FRAMES = 2000       # validation frames per policy, evenly spaced
AGAIN = 85


def catch_signals():
    """Return a function that says whether SIGUSR1 or SIGTERM has arrived. Long loops ask it and leave with exit code 85."""
    got = []
    for s in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(s, lambda num, frame: got.append(num))
    return lambda: bool(got)


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class Block(nn.Module):
    """Two convolutions with a skip. Upsampling is a plain resize: transposed convolutions leave a periodic pattern in the high band."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
                                 nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU())
        self.skip = nn.Conv2d(cin, cout, 1)

    def forward(self, x: Tensor) -> Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.skip(x) + self.net(x)


class Decoder(nn.Module):
    """[B,192] -> [B,3,64,64] in 0..1. The network only draws the difference from the median training frame."""

    def __init__(self, width: tuple[int, ...]):
        super().__init__()
        self.width = tuple(width)
        # A latent codes a position by its values, a picture by which pixels are lit. Hidden layers make that change much faster to learn: the
        # slow test in tests/test_rollout.py kept 9% of the high band after 400 small batches without them, 30% with them.
        self.stem = nn.Sequential(nn.Linear(C.EMBED, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, width[0] * 16))
        self.blocks = nn.Sequential(*[Block(a, b) for a, b in zip(width, width[1:])])   # 4 -> 8 -> 16 -> 32 -> 64 pixels
        self.out = nn.Conv2d(width[-1], 3, 3, padding=1)
        self.register_buffer("z_mean", torch.zeros(C.EMBED))
        self.register_buffer("z_std", torch.ones(C.EMBED))
        self.register_buffer("median", torch.zeros(3, C.SIZE, C.SIZE))
        self.register_buffer("roundtrip_cov", torch.zeros(C.EMBED, C.EMBED, dtype=torch.float64))   # of E(D(z)) - z, z = E(real frame)

    def forward(self, z: Tensor) -> Tensor:
        h = self.stem((z - self.z_mean) / self.z_std).view(len(z), self.width[0], 4, 4)
        return self.median + self.out(self.blocks(h))

    @torch.no_grad()
    def frames(self, z: Tensor, batch: int = 512) -> Tensor:
        """Latents [N,192] on the decoder's device -> uint8 [N,64,64,3] there."""
        assert not self.training
        x = [(self(p.float()).clamp(0, 1) * 255).round().to(torch.uint8).movedim(1, -1) for p in z.split(batch)]
        return torch.cat(x)

    def decode(self, latents: np.ndarray) -> np.ndarray:
        """float [N,192] -> uint8 [N,64,64,3]"""
        return self.frames(torch.as_tensor(np.asarray(latents, np.float32), device=self.median.device)).cpu().numpy()

    def save(self, path) -> None:
        with io.atomic(path) as tmp:
            torch.save({"width": self.width, "model": self.state_dict()}, tmp)

    @classmethod
    def load(cls, path, device="cpu") -> "Decoder":
        ck = torch.load(path, map_location="cpu", weights_only=True)
        dec = cls(ck["width"])
        dec.load_state_dict(ck["model"])
        return dec.to(device).eval().requires_grad_(False)


# ------------------------------------------------------------------------------------------------ training
def train(pixels: np.ndarray, Z: np.ndarray, last, steps: int, stop, dev: str, seed: int = 0) -> Decoder | None:
    """Fit D on (E(x), x). Returns None if a signal arrived first; the state is then in `last`.

    Loss: L1, with extra weight on pixels that differ from the median frame. The weight falls from MOVING_WEIGHT to 1 over the training.
    The boxers and the scoreboard cover about 4% of a frame, so plain L1 first settles on drawing no boxers at all; at weight 20 they count
    about as much as the background. Kept to the end, the weight would draw sprites too fat wherever the latent leaves an edge open
    (1.5 to 2 times the true low-band power in a test on real frames), so training ends on plain L1.
    """
    torch.manual_seed(seed)
    dec = Decoder(WIDTH).to(dev)
    dec.median[:] = torch.as_tensor(np.median(pixels[::max(1, len(pixels) // 2000)], 0) / 255).movedim(-1, 0)
    dec.z_mean[:], dec.z_std[:] = torch.as_tensor(Z.mean(0)), torch.as_tensor(Z.std(0) + 1e-6)
    opt = torch.optim.AdamW(dec.parameters(), LR, weight_decay=1e-4)
    first = 0
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=True)
        if ck["steps"] != steps:
            raise SystemExit(f"{last} belongs to a {ck['steps']}-step training, not {steps}. Use --force to start again.")
        dec.load_state_dict(ck["model"]), opt.load_state_dict(ck["opt"])
        first = ck["step"]
        print(f"decoder resumes at step {first}", flush=True)

    def save(step):
        with io.atomic(last) as tmp:
            torch.save({"model": dec.state_dict(), "opt": opt.state_dict(), "step": step, "steps": steps}, tmp)

    X, Zt = torch.as_tensor(pixels, device=dev), torch.as_tensor(Z, device=dev)
    warm, saved, began = max(1, steps // 50), time.time(), time.time()
    dec.train()
    for i in range(first, steps):
        if stop():
            save(i)
            print(f"signal: decoder saved at step {i}", flush=True)
            return None
        # The batch depends only on (seed, step), so an interrupted training continues exactly where it was
        rows = torch.as_tensor(np.random.default_rng([seed, i]).integers(len(X), size=BATCH), device=dev)
        x = X[rows].movedim(-1, 1).float() / 255
        for g in opt.param_groups:
            g["lr"] = LR * min((i + 1) / warm, 0.5 * (1 + math.cos(math.pi * i / steps)))
        with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
            y = dec(Zt[rows])
        weight = MOVING_WEIGHT ** (1 - i / steps)
        moving = ((x - dec.median).abs() > MOVING_LEVELS / 255).any(1, keepdim=True)
        loss = ((y.float() - x).abs() * torch.where(moving, weight, 1.0)).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(dec.parameters(), 1.0)
        opt.step()
        if i % max(1, steps // 30) == 0 or i == steps - 1:
            if not math.isfinite(loss.item()):
                raise SystemExit(f"decoder loss is {loss.item()} at step {i}")
            print(f"decoder step {i}/{steps} loss {loss.item():.5f} {(i + 1 - first) / (time.time() - began):.1f} steps/s", flush=True)
        if time.time() - saved > SAVE_SECONDS:
            save(i + 1)
            saved = time.time()
    return dec.eval().requires_grad_(False)


# ------------------------------------------------------------------------------------------------ evaluation
def band_power(frames: np.ndarray) -> dict[str, np.ndarray]:
    """Absolute power per band and frame. (Project 1's band_energy gives shares of the total, which hide a uniform fade.)"""
    from spectral_forensics.spectra import BANDS, radial_power
    P = radial_power(frames)
    return {b: P[..., lo:hi].sum(-1) for b, (lo, hi) in BANDS.items()}


def spaced(rows: np.ndarray, n: int) -> np.ndarray:
    return rows[np.linspace(0, len(rows) - 1, min(n, len(rows))).astype(int)]


def compare(real: np.ndarray, dec: np.ndarray, median: np.ndarray) -> dict:
    """Band power, band correlation and tracker position of decoded frames against the real ones."""
    from spectral_forensics.spectra import band_limited_corr_all, to_luma
    pr, pd = band_power(real), band_power(dec)
    pm = band_power(median[None])
    tr, td = io.track_positions(real), io.track_positions(dec)
    out = {"n": len(real), "l1_levels": float(np.abs(real.astype(np.float32) - dec).mean()),
           "power_ratio": {b: float(np.median(pd[b] / pr[b])) for b in pr},
           "correlation": {b: float(np.nanmedian(v)) for b, v in band_limited_corr_all(to_luma(dec), to_luma(real)).items()},
           # what a decoder that only ever draws the static background would score
           "power_ratio_background_only": {b: float(np.median(pm[b] / pr[b])) for b in pr}}
    for k, name in enumerate(C.OBJECTS):
        seen, found = np.isfinite(tr[:, k, 0]), np.isfinite(td[:, k, 0])
        err = np.linalg.norm(tr[:, k] - td[:, k], axis=1)[seen & found]
        out[name] = {"median_px_err": float(np.median(err)) if len(err) else None, "p90_px_err": float(np.percentile(err, 90)) if len(err) else None,
                     "miss_rate": float(1 - found[seen].mean()) if seen.any() else None}
    return out


def roundtrip_errors(model: WorldModel, dec: Decoder, Z: np.ndarray) -> np.ndarray:
    return encode_frames(model, dec.decode(Z)) - Z


def evaluate(model: WorldModel, dec: Decoder, d: io.Dataset) -> dict:
    median = (dec.median * 255).round().to(torch.uint8).movedim(0, -1).cpu().numpy()
    out = {}
    for p, name in enumerate(C.POLICIES):
        x = d.pixels[spaced(d.frames(C.VAL, p), EVAL_FRAMES)]
        Z = encode_frames(model, x)
        e = roundtrip_errors(model, dec, Z)
        out[name] = compare(x, dec.decode(Z), median)
        # 1 would mean that a round trip moves a latent as far as swapping it for the average latent
        out[name]["roundtrip_error_rel"] = float(np.sqrt((e ** 2).sum(1).mean() / Z.var(0).sum()))
        # the part of the error that is the same for every frame; the noise arm has no such constant push
        out[name]["roundtrip_bias_share"] = float((e.mean(0) ** 2).sum() / (e ** 2).sum(1).mean())
        power, corr = out[name]["power_ratio"]["high"], out[name]["correlation"]["high"]
        out[name]["keeps_high_band"] = power >= C.MIN_HIGH_POWER and corr >= C.MIN_HIGH_CORR
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--train-steps", type=int, default=STEPS, help="decoder updates (smaller only for tests)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    stop, dev = catch_signals(), device()
    out = paths.eval_dir(a.run, a.step)
    pt, js, last = out / "decoder.pt", out / "decoder.json", out / "decoder_last.pt"
    if a.force:
        for f in (js, pt, last):
            f.unlink(missing_ok=True)
    if pt.exists() and js.exists():
        print(f"{pt} exists, nothing to do", flush=True)
        return 0
    model, d = load_model(paths.checkpoint(a.run, a.step), dev), io.read_dataset()
    if not pt.exists():
        x = d.pixels[d.frames(C.TRAIN)]
        print(f"{a.run} step {a.step}: encoding {len(x)} training frames on {dev}", flush=True)
        dec = train(x, encode_frames(model, x), last, a.train_steps, stop, dev)
        if dec is None:
            return AGAIN
        val = np.concatenate([spaced(d.frames(C.VAL, p), EVAL_FRAMES) for p in range(len(C.POLICIES))])
        dec.roundtrip_cov[:] = torch.as_tensor(np.cov(roundtrip_errors(model, dec, encode_frames(model, d.pixels[val])), rowvar=False))
        dec.save(pt)
    res = {"run": a.run, "step": a.step, "train_steps": a.train_steps, **evaluate(model, Decoder.load(pt, dev), d)}
    io.write_json(js, res)
    last.unlink(missing_ok=True)
    for p in C.POLICIES:
        r = res[p]
        print(f"{p}: power kept " + " ".join(f"{b} {v:.2f}" for b, v in r["power_ratio"].items())
              + f" | player error {r['player']['median_px_err']} px, missed {r['player']['miss_rate']} | high band ok: {r['keeps_high_band']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
