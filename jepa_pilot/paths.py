"""Where things live. Everything large goes under WORK (scratch on FarmShare); small results go in the repository."""
from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def work() -> Path:
    """$JEPA_WORK, else the path setup_farmshare.sh wrote to .work_path, else ./work."""
    if os.environ.get("JEPA_WORK"):
        return Path(os.environ["JEPA_WORK"])
    f = REPO / ".work_path"
    return Path(f.read_text().strip()) if f.exists() else REPO / "work"


def results() -> Path:
    return Path(os.environ.get("JEPA_RESULTS", REPO / "results"))


def p1_root() -> Path:
    """Project 1's clone (its results/, labeling/, data/ and third_party/ folders)."""
    import spectral_forensics
    return Path(spectral_forensics.__file__).resolve().parents[1]


def dataset() -> Path:
    return work() / "data" / "boxing.h5"


def baseline() -> Path:
    return work() / "data" / "baseline.npz"


def run_dir(name: str) -> Path:
    return work() / "runs" / name


def checkpoint(name: str, step: int | None = None) -> Path:
    """step=None is the resumable latest checkpoint; otherwise a kept one."""
    return run_dir(name) / ("last.pt" if step is None else f"step_{step:07d}.pt")


def eval_dir(name: str, step: int) -> Path:
    """Probes and decoder for one checkpoint."""
    return run_dir(name) / "eval" / f"{step:07d}"


def run_label(name: str, step: int) -> str:
    """The `run` field of JEPA rollouts, e.g. final_s0@0060000."""
    return f"{name}@{step:07d}"


def parse_label(label: str) -> tuple[str, int]:
    name, step = label.rsplit("@", 1)
    return name, int(step)


def rollout_dir(set_name: str, arm: str, run: str) -> Path:
    return work() / "rollouts" / set_name / arm / run


def rollout_file(set_name: str, arm: str, run: str, seed: int, t0: int = 0) -> Path:
    return rollout_dir(set_name, arm, run) / f"s{seed}_t{t0}.npz"
