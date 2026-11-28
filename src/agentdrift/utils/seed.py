"""Global seeding for reproducible runs."""

from __future__ import annotations

import os
import random
import sys

import numpy as np

DEFAULT_SEED = 42


def set_seed(seed: int = DEFAULT_SEED) -> int:
    """Seed Python, NumPy and, if the caller has ALREADY imported it, PyTorch (CPU, CUDA and Apple MPS).

    PyTorch is never imported here: its wheel ships its own OpenMP runtime (torch/lib/libomp.dylib), and loading it
    next to the Homebrew libomp used by LightGBM crashes LightGBM's threads with a segmentation fault (exit 139,
    JOURNAL 27/11, AI_AUDIT). A module that uses PyTorch imports it first, then calls `set_seed`.

    PyTorch is not fully deterministic on MPS: some kernels have no deterministic version. Runs on MPS record
    their device (`torch_device`), and a model trained there is rerun once on one split to measure the residual
    variance (PLAN_MODELES, step 0)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch = sys.modules.get("torch")
    if torch is None:
        return seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return seed


def torch_device() -> str:
    """PyTorch device of this process: "cuda", "mps" or "cpu"; "not loaded" when PyTorch was not imported (never
    imported here, see `set_seed`)."""
    torch = sys.modules.get("torch")
    if torch is None:
        return "not loaded"
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"
