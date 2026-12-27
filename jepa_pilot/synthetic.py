"""Fake Boxing for tests: two coloured boxes that Project 1's tracker can find. The player obeys the actions."""
from __future__ import annotations

import numpy as np

from . import constants as C
from .io import Rollout, save_rollout, track_positions, write_dataset

BG, WHITE, BLACK = (110, 156, 66), (214, 214, 214), (0, 0, 0)
# Boxing's 18 actions: noop, fire, then up right left down upright upleft downright downleft, and the same eight with fire
_DIRS = [(0, 0), (0, 0)] + 2 * [(0, -1), (1, 0), (-1, 0), (0, 1), (1, -1), (-1, -1), (1, 1), (-1, 1)]
LO, HI = np.array([17.0, 16.0]), np.array([46.0, 48.0])


def random_actions(T: int, rng: np.random.Generator) -> np.ndarray:
    a = np.empty(T, np.int64)
    for t in range(T):
        a[t] = rng.integers(C.N_ACTIONS) if t == 0 or rng.random() < C.HOLD_P else a[t - 1]
    return a


def simulate(actions: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """True positions [T, object, xy]; actions[t] moves the player between frames t and t+1."""
    T = len(actions)
    p = np.empty((T, 2, 2))
    p[0] = [[22, 24], [40, 40]]
    for t in range(1, T):
        p[t, 0] = np.clip(p[t - 1, 0] + 1.5 * np.array(_DIRS[actions[t - 1]]), LO, HI)
        p[t, 1] = np.clip(p[t - 1, 1] + rng.integers(-1, 2, 2), LO, HI)
    return p


def render(positions: np.ndarray) -> np.ndarray:
    """[T, object, xy] -> uint8 frames; boxes of 4x6 pixels. NaN positions are not drawn."""
    f = np.empty((len(positions), C.SIZE, C.SIZE, 3), np.uint8)
    f[:] = BG
    for t, objs in enumerate(positions):
        for (x, y), col in list(zip(objs, (WHITE, BLACK)))[::-1]:
            if np.isfinite(x):
                x, y = int(round(x)), int(round(y))
                f[t, y - 3:y + 3, x - 2:x + 2] = col
    return f


def make_dataset(path, n_train: int = 3, n_val: int = 1, ep_len: int = 80, seed: int = 0) -> None:
    """A small .h5 with n_train + n_val episodes per policy (both policies use random actions here)."""
    rng = np.random.default_rng(seed)
    px, act, lab, split, pol, sd = [], [], [], [], [], []
    for policy in (C.AGENT, C.RANDOM):
        for i in range(n_train + n_val):
            a = random_actions(ep_len, rng)
            p = simulate(a, rng)
            f = render(p)
            clock = np.linspace(100, 0, ep_len)[:, None]
            score = np.sort(rng.integers(0, 5, (ep_len, 2)), 0)
            px.append(f), act.append(a)
            lab.append(np.concatenate([p.reshape(ep_len, 4), clock, score, track_positions(f).reshape(ep_len, 4)], 1))
            split.append(C.TRAIN if i < n_train else C.VAL), pol.append(policy)
            sd.append((10000 if i < n_train else 20000) + 100 * policy + i)
    n = len(px)
    write_dataset(path, np.concatenate(px), np.concatenate(act), np.zeros((n * ep_len, 128), np.uint8), np.concatenate(lab),
                  [ep_len] * n, split, pol, sd)


def make_eval_set(set_name: str, n: int = 6, T: int = 80, runs: tuple[str, ...] = ("orig", "r0", "r1"), sigma: float = 0.6) -> None:
    """Fake `real` rollouts plus `diamond` rollouts whose positions random-walk away from the truth."""
    for seed in list(C.SEEDS[set_name])[:n]:
        rng = np.random.default_rng(seed)
        a = random_actions(T, rng)
        p = simulate(a, rng)
        f, pol = render(p), C.SET_POLICY[set_name]
        save_rollout(set_name, Rollout(seed, "real", "real", a, track_positions(f), frames=f, policy=pol))
        for run in runs:
            drift = np.cumsum(rng.normal(0, sigma, p.shape), 0)
            drift -= drift[C.CTX - 1]
            drift[:C.CTX] = 0
            g = render(np.clip(p + drift, LO, HI))
            save_rollout(set_name, Rollout(seed, "diamond", run, a, track_positions(g), frames=g, policy=pol))


def make_baseline(path, n_starts: int = 20, T: int = 80, seed: int = 1) -> None:
    """Fake baseline.npz (format in docs/interfaces.md)."""
    from .io import atomic
    rng = np.random.default_rng(seed)
    pos = np.stack([[simulate(random_actions(T, rng), rng) for _ in range(n_starts)] for _ in C.POLICIES]).astype(np.float32)
    mean = np.stack([render(p.reshape(-1, 2, 2)[::7]).mean(0) for p in pos]).round().astype(np.uint8)
    with atomic(path) as tmp:
        np.savez(tmp, starts_pos=pos, mean_pos=np.nanmean(pos, 1), mean_frame=mean)
