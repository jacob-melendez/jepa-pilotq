"""LeWorldModel for 64x64 Boxing: construction, checkpoints and latent rollouts.

All pixel normalisation happens here. Callers only ever pass uint8 frames [..., 64, 64, 3].
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from . import constants as C
from .io import atomic
from .vendor.lewm.jepa import JEPA
from .vendor.lewm.module import MLP, ARPredictor, Embedder, SIGReg


class WorldModel(nn.Module):
    """config["model"]: patch, enc_layers, pred_layers, proj_dim, dropout (LeWM's defaults are in configs/base.toml)."""

    def __init__(self, config: dict):
        super().__init__()
        from transformers import ViTConfig, ViTModel
        m, D = config["model"], C.EMBED
        self.config = config
        vit = ViTModel(ViTConfig(hidden_size=D, num_hidden_layers=m["enc_layers"], num_attention_heads=3, intermediate_size=4 * D,
                                 image_size=C.SIZE, patch_size=m["patch"]), add_pooling_layer=False, use_mask_token=False)
        mlp = lambda: MLP(D, m["proj_dim"], D, norm_fn=nn.BatchNorm1d)
        self.jepa = JEPA(vit, ARPredictor(num_frames=C.CTX, input_dim=D, hidden_dim=D, output_dim=D, depth=m["pred_layers"], heads=16,
                                          mlp_dim=2048, dim_head=64, dropout=m["dropout"]),
                         Embedder(input_dim=C.N_ACTIONS, emb_dim=D), mlp(), mlp())
        self.sigreg = SIGReg(knots=17, num_proj=1024)
        self.register_buffer("px_mean", torch.tensor([0.485, 0.456, 0.406])[:, None, None], persistent=False)
        self.register_buffer("px_std", torch.tensor([0.229, 0.224, 0.225])[:, None, None], persistent=False)

    # ---- pieces
    def _pixels(self, frames: Tensor) -> Tensor:
        assert frames.dtype == torch.uint8 and frames.shape[-3:] == (C.SIZE, C.SIZE, 3), (frames.dtype, frames.shape)
        return (frames.movedim(-1, -3).float() / 255 - self.px_mean) / self.px_std

    def encode(self, frames: Tensor) -> Tensor:
        """uint8 [B,64,64,3] -> [B,192]. BatchNorm makes the result depend on the batch unless the model is in eval mode."""
        return self.jepa.encode({"pixels": self._pixels(frames)[:, None]})["emb"][:, 0]

    def embed_actions(self, actions: Tensor) -> Tensor:
        """integer [B,T] -> [B,T,192]"""
        return self.jepa.action_encoder(F.one_hot(actions.long(), C.N_ACTIONS).float())

    def predict(self, z: Tensor, a: Tensor) -> Tensor:
        """z, a: [B,H,192] with H <= 4 -> next latent at every position, [B,H,192]"""
        return self.jepa.predict(z, a)

    def losses(self, frames: Tensor, actions: Tensor) -> dict[str, Tensor]:
        """LeWM's training losses on windows of CTX+1 frames: uint8 [B,5,64,64,3], integer [B,5]."""
        z = self.jepa.encode({"pixels": self._pixels(frames)})["emb"]
        pred = self.predict(z[:, :C.CTX], self.embed_actions(actions[:, :C.CTX]))
        return {"pred": (pred - z[:, 1:]).pow(2).mean(), "sigreg": self.sigreg(z.transpose(0, 1)), "emb": z}

    # ---- rollouts
    @torch.no_grad()
    def rollout(self, z_ctx: Tensor, actions: Tensor, feedback: Callable[[Tensor, int], Tensor] | None = None) -> Tensor:
        """Open-loop rollout. z_ctx [B,4,192] are the context latents, actions integer [B,T] -> latents [B,T,192].

        latents[:, :4] = z_ctx. For t >= 4, latents[:, t] is the prediction from latents t-4..t-1 and actions t-4..t-1.
        `feedback(prediction, t)` returns what the model is shown instead of its own prediction at later steps; the returned
        latents are always the predictions themselves.
        """
        assert not self.training, "call .eval() first: BatchNorm would mix the batch"
        T, H = actions.shape[1], C.CTX
        assert z_ctx.shape[1] == H
        a, out, seen = self.embed_actions(actions), list(z_ctx.unbind(1)), list(z_ctx.unbind(1))
        for t in range(H, T):
            z = self.predict(torch.stack(seen[t - H:t], 1), a[:, t - H:t])[:, -1]
            out.append(z)
            seen.append(z if feedback is None else feedback(z, t))
        return torch.stack(out, 1)


def build_model(config: dict) -> WorldModel:
    return WorldModel(config)


def save_checkpoint(path: str | Path, model: WorldModel, step: int, opt=None, rng=None, extra: dict | None = None) -> None:
    with atomic(path) as tmp:
        torch.save({"model": model.state_dict(), "opt": opt, "step": step, "rng": rng, "config": model.config, **(extra or {})}, tmp)


def load_model(path: str | Path, device: str | torch.device = "cpu") -> WorldModel:
    """The only way evaluation code opens a checkpoint: eval mode, no gradients, `.step` and `.config` set."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ck["config"])
    model.load_state_dict(ck["model"])
    model.step = ck["step"]
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def encode_frames(model: WorldModel, frames, batch: int = 512):
    """uint8 numpy [N,64,64,3] -> float32 numpy [N,192], in batches on the model's device."""
    import numpy as np
    assert not model.training
    dev = model.px_mean.device
    out = [model.encode(torch.as_tensor(np.ascontiguousarray(frames[i:i + batch]), device=dev)).float().cpu().numpy()
           for i in range(0, len(frames), batch)]
    return np.concatenate(out)
