# Copyright (c) 2026 JAMS Authors.
"""Deterministic seeding and execution environment metadata utilities."""

from __future__ import annotations

import datetime as dt
import os
import platform
import random
import shutil
import subprocess
import sys
from importlib import metadata
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from pathlib import Path

REQUIRED_CUBLAS_CONFIG = ":4096:8"


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch deterministically.

    Args:
        seed: Non-negative integer seed for all RNG backends.

    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", REQUIRED_CUBLAS_CONFIG)
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(mode=True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_rng(seed: int) -> np.random.Generator:
    """Create a deterministic NumPy PCG64 generator.

    Args:
        seed: Integer seed for the generator.

    Returns:
        A seeded ``np.random.Generator`` instance.

    """
    return np.random.Generator(np.random.PCG64(seed))


def seed_worker(worker_id: int) -> None:
    """Seed a PyTorch DataLoader worker process deterministically.

    Args:
        worker_id: Worker index assigned by PyTorch DataLoader.

    """
    worker_seed = (torch.initial_seed() + worker_id) % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)  # noqa: NPY002
    torch.manual_seed(worker_seed)


def get_git_commit_hash(repo_root: Path | None = None) -> str:
    """Return the current git commit SHA, or ``'unknown'`` if unavailable.

    Args:
        repo_root: Optional repository root directory.

    Returns:
        Full commit hash string or ``'unknown'``.

    """
    git_bin = shutil.which("git")
    if git_bin is None:
        return "unknown"
    try:
        completed = subprocess.run(  # noqa: S603
            [git_bin, "rev-parse", "HEAD"],
            cwd=str(repo_root) if repo_root is not None else None,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return completed.stdout.strip() or "unknown"


def _safe_package_version(package_name: str) -> str:
    """Return installed package version or ``'not-installed'``."""
    try:
        return metadata.version(package_name)
    except metadata.PackageNotFoundError:
        return "not-installed"


def _read_cpu_model() -> str:
    """Return a human-readable CPU model string."""
    proc_name = platform.processor()
    if proc_name:
        return proc_name
    return platform.machine() or "unknown"


def capture_environment(seed: int, repo_root: Path | None = None) -> dict[str, Any]:
    """Capture runtime software, hardware, and determinism metadata.

    Args:
        seed: Run seed to record alongside environment details.
        repo_root: Optional repository root for git hash resolution.

    Returns:
        Dictionary suitable for serializing to ``env.json``.

    """
    gpu_model = "cpu"
    vram_gb = 0.0
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_model = torch.cuda.get_device_name(0)
        vram_gb = round(props.total_memory / (1024**3), 3)

    return {
        "utc_timestamp": dt.datetime.now(dt.UTC).isoformat(),
        "git_commit": get_git_commit_hash(repo_root),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda or "none",
        "lightgbm_version": _safe_package_version("lightgbm"),
        "scikit_learn_version": _safe_package_version("scikit-learn"),
        "scipy_version": _safe_package_version("scipy"),
        "timm_version": _safe_package_version("timm"),
        "numpy_version": np.__version__,
        "cpu_model": _read_cpu_model(),
        "gpu_model": gpu_model,
        "vram_gb": vram_gb,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG", ""),
        "seed": seed,
    }
