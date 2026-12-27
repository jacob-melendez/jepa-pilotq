"""File formats shared by all stages. The formats are described in docs/interfaces.md."""
from __future__ import annotations

import json
import os
import re
import shutil
import tomllib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from . import constants as C
from . import paths


@contextmanager
def atomic(path: str | Path):
    """Yield a temporary path in the same folder; rename it over `path` only if the block succeeds."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.uname().nodename}.{os.getpid()}.tmp{path.suffix}")
    try:
        yield tmp
        with open(tmp, "rb") as f:
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path: str | Path, obj) -> None:
    with atomic(path) as tmp:
        tmp.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")


def read_json(path: str | Path):
    return json.loads(Path(path).read_text())


# ------------------------------------------------------------------------------------------------ configs
def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Read a TOML config and apply `section.key=value` overrides (values are TOML literals; bare words are strings).
    `extends = "other.toml"` starts from another file. Unknown keys are an error, so typos can't pass silently."""
    path = Path(path)
    cfg = tomllib.loads(path.read_text())
    if "extends" in cfg:
        base = load_config(path.parent / cfg.pop("extends"))
        for sec, vals in cfg.items():
            _update(base, sec, vals)
        cfg = base
    for item in overrides or []:
        key, _, raw = item.partition("=")
        sec, _, name = key.partition(".")
        try:
            val = tomllib.loads(f"v = {raw}")["v"]
        except tomllib.TOMLDecodeError:
            val = raw
        _update(cfg, sec, {name: val})
    return cfg


def _update(cfg: dict, sec: str, vals: dict) -> None:
    for k, v in vals.items():
        if k not in cfg.get(sec, {}):
            raise KeyError(f"unknown config key {sec}.{k}")
        cfg[sec][k] = type(cfg[sec][k])(v) if isinstance(cfg[sec][k], float) else v


# ------------------------------------------------------------------------------------------------ dataset
def write_dataset(path, pixels, action, ram, labels, ep_len, ep_split, ep_policy, ep_seed) -> None:
    """`action` is integer [N]; it is stored one-hot, which is what LeWM reads."""
    ep_len = np.asarray(ep_len, np.int64)
    N = int(ep_len.sum())
    onehot = np.zeros((N, C.N_ACTIONS), np.float32)
    onehot[np.arange(N), np.asarray(action)] = 1
    assert len(pixels) == len(ram) == len(labels) == N and np.shape(labels)[1] == len(C.LABELS)
    with atomic(path) as tmp, h5py.File(tmp, "w") as f:
        f.create_dataset("pixels", data=np.asarray(pixels, np.uint8), chunks=(min(N, 64), C.SIZE, C.SIZE, 3), compression="lzf")
        f["action"], f["ram"], f["labels"] = onehot, np.asarray(ram, np.uint8), np.asarray(labels, np.float32)
        f["ep_len"], f["ep_offset"] = ep_len, np.concatenate([[0], np.cumsum(ep_len)[:-1]])
        f["ep_split"], f["ep_policy"] = np.asarray(ep_split, np.int64), np.asarray(ep_policy, np.int64)
        f["ep_seed"] = np.asarray(ep_seed, np.int64)
        f.attrs["label_names"] = list(C.LABELS)


@dataclass
class Dataset:
    pixels: np.ndarray      # uint8 [N,64,64,3]
    action: np.ndarray      # int64 [N], decoded from one-hot
    ram: np.ndarray
    labels: np.ndarray      # float32 [N, len(LABELS)]
    ep_len: np.ndarray
    ep_offset: np.ndarray
    ep_split: np.ndarray
    ep_policy: np.ndarray
    ep_seed: np.ndarray

    def episodes(self, split: int | None = None, policy: int | None = None) -> np.ndarray:
        ok = np.ones(len(self.ep_len), bool)
        if split is not None:
            ok &= self.ep_split == split
        if policy is not None:
            ok &= self.ep_policy == policy
        return np.flatnonzero(ok)

    def frames(self, split: int | None = None, policy: int | None = None) -> np.ndarray:
        """Row indices of all frames in the chosen episodes."""
        e = self.episodes(split, policy)
        return np.concatenate([np.arange(self.ep_offset[i], self.ep_offset[i] + self.ep_len[i]) for i in e]) if len(e) else np.empty(0, int)

    def windows(self, length: int, split: int | None = None, policy: int | None = None) -> np.ndarray:
        """First rows of every window of `length` frames that stays inside one episode."""
        e = self.episodes(split, policy)
        w = [np.arange(self.ep_offset[i], self.ep_offset[i] + self.ep_len[i] - length + 1) for i in e]
        return np.concatenate(w) if w else np.empty(0, int)


def read_dataset(path=None) -> Dataset:
    with h5py.File(path or paths.dataset(), "r") as f:
        d = {k: f[k][:] for k in ("pixels", "ram", "labels", "ep_len", "ep_offset", "ep_split", "ep_policy", "ep_seed")}
        return Dataset(action=f["action"][:].argmax(1).astype(np.int64), **d)


# ------------------------------------------------------------------------------------------------ rollouts
@dataclass
class Rollout:
    seed: int
    arm: str
    run: str
    actions: np.ndarray                     # int64 [T]; actions[t] turns frame t into frame t+1
    positions: np.ndarray                   # float32 [T, object, xy], NaN = not found
    latents: np.ndarray | None = None       # float32 [T,192]
    frames: np.ndarray | None = None        # uint8 [T,64,64,3]
    t0: int = 0                             # episode step of index 0 (non-zero only in VAL)
    policy: int = C.AGENT


def save_rollout(set_name: str, r: Rollout) -> Path:
    T = len(r.actions)
    assert r.arm in C.ARMS, r.arm
    assert r.positions.shape == (T, len(C.OBJECTS), 2), r.positions.shape
    d = dict(seed=r.seed, arm=r.arm, run=r.run, t0=r.t0, policy=r.policy,
             actions=np.asarray(r.actions, np.int64), positions=np.asarray(r.positions, np.float32))
    if r.latents is not None:
        assert r.latents.shape == (T, C.EMBED)
        d["latents"] = np.asarray(r.latents, np.float32)
    if r.frames is not None:
        assert r.frames.shape == (T, C.SIZE, C.SIZE, 3) and r.frames.dtype == np.uint8
        d["frames"] = r.frames
    path = paths.rollout_file(set_name, r.arm, r.run, r.seed, r.t0)
    with atomic(path) as tmp:
        np.savez_compressed(tmp, **d)
    return path


def load_rollout(path: str | Path) -> Rollout:
    with np.load(path) as z:
        g = lambda k: z[k] if k in z.files else None
        return Rollout(int(z["seed"]), str(z["arm"]), str(z["run"]), z["actions"], z["positions"], g("latents"), g("frames"),
                       int(z["t0"]), int(z["policy"]))


def load_rollouts(set_name: str, arm: str, run: str, expect: int | None = None) -> list[Rollout]:
    """All rollouts of one arm and run, sorted by (seed, t0). `expect` makes a missing file an error."""
    key = lambda p: tuple(int(x) for x in re.match(r"s(\d+)_t(\d+)$", p.stem).groups())
    files = sorted(paths.rollout_dir(set_name, arm, run).glob("s*_t*.npz"), key=key)
    if expect is not None and len(files) != expect:
        raise FileNotFoundError(f"{set_name}/{arm}/{run}: expected {expect} rollouts, found {len(files)}")
    return [load_rollout(f) for f in files]


def list_runs(set_name: str, arm: str) -> list[str]:
    d = paths.work() / "rollouts" / set_name / arm
    return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []


def drop_rollouts(run: str, step: int | None = None, sets: tuple[str, ...] = ("VAL", "P20", "R20")) -> None:
    """Call before a run (or one step's probe or decoder) is made anew: rollouts are skipped if their file exists, so those of the earlier
    model would pass for the new one's. VAL is deleted. The test sets are never scored twice by accident: there it stops instead."""
    old = {s: sorted((paths.work() / "rollouts" / s).glob(f"*/{run}@{'*' if step is None else f'{step:07d}*'}")) for s in sets}
    if scored := [d for s, dirs in old.items() if s != "VAL" for d in dirs]:
        # the reason comes last, because status.sh shows only the end of a log
        raise SystemExit("\n".join([*map(str, scored), f"The test sets were already scored with an earlier version of {run}. If they really "
                                    f"should be scored again, delete the {len(scored)} folders above by hand first."]))
    for d in old.get("VAL", ()):
        shutil.rmtree(d)
        print(f"deleted {d}: made by an earlier version of {run}", flush=True)


def track_positions(frames: np.ndarray) -> np.ndarray:
    """Project 1's colour tracker on uint8 [T,64,64,3] -> float32 [T, object, xy], NaN where an object isn't found."""
    from spectral_forensics.tracking import track
    t = track(frames, C.GAME)
    return np.stack([np.where(t[n][:, :1] > 0, t[n][:, 1:3], np.nan) for n in C.P1_OBJECTS], 1).astype(np.float32)
