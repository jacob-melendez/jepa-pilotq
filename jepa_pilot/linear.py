"""Closed-form linear probe (ridge on standardised latents)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .io import atomic


@dataclass
class LinearProbe:
    W: np.ndarray   # [D, k]
    b: np.ndarray   # [k]

    def __call__(self, Z: np.ndarray) -> np.ndarray:
        return (np.asarray(Z, np.float64) @ self.W + self.b).astype(np.float32)

    def save(self, path) -> None:
        with atomic(path) as tmp:
            np.savez(tmp, W=self.W, b=self.b)

    @classmethod
    def load(cls, path) -> "LinearProbe":
        with np.load(path) as z:
            return cls(z["W"], z["b"])


def fit_linear_probe(Z: np.ndarray, y: np.ndarray, alpha: float = 1e-4) -> LinearProbe:
    """Z [N,D], y [N,k]. Rows with a missing (NaN) target are dropped. `alpha` is the ridge weight per sample."""
    Z, y = np.asarray(Z, np.float64), np.asarray(y, np.float64)
    ok = np.isfinite(y).all(1)
    Z, y = Z[ok], y[ok]
    mu, sd, my = Z.mean(0), Z.std(0) + 1e-8, y.mean(0)
    X = (Z - mu) / sd
    W = np.linalg.solve(X.T @ X / len(X) + alpha * np.eye(X.shape[1]), X.T @ (y - my) / len(X)) / sd[:, None]
    return LinearProbe(W, my - mu @ W)


def probe_scores(y: np.ndarray, yhat: np.ndarray) -> dict:
    """R2 and RMSE per column over rows with a target, on whatever split the caller passes."""
    ok = np.isfinite(y).all(1)
    y, e = np.asarray(y, np.float64)[ok], np.asarray(yhat, np.float64)[ok] - y[ok]
    var = y.var(0)
    r2 = np.where(var > 0, 1 - (e ** 2).mean(0) / np.where(var > 0, var, 1), np.nan)
    return {"r2": r2.tolist(), "rmse": np.sqrt((e ** 2).mean(0)).tolist(), "n": int(ok.sum())}


def effective_rank(Z: np.ndarray) -> dict:
    """How many directions the embeddings [n, d] really use, from the eigenvalues of their covariance (d = all of them equally)."""
    ev = np.linalg.eigvalsh(np.cov(Z.astype(np.float64).T)).clip(1e-30)
    q = ev / ev.sum()
    return {"participation": float(1 / (q ** 2).sum()), "entropy": float(np.exp(-(q * np.log(q)).sum()))}
