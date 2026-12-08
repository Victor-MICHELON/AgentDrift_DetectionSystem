"""Helpers shared by the command-line pipelines: logging, provenance and JSON output."""

from __future__ import annotations

import logging
import subprocess

import numpy as np

from agentdrift.config import ROOT


def setup_logging(level: int = logging.INFO, timestamps: bool = False) -> None:
    """Log format of every pipeline: `LEVEL module: message` (optionally preceded by the time)."""
    fmt = "%(levelname)s %(name)s: %(message)s"
    logging.basicConfig(level=level, format=f"%(asctime)s {fmt}" if timestamps else fmt)


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()


def git_dirty() -> bool:
    """True when tracked files have uncommitted changes (untracked files are ignored)."""
    return bool(_git("status", "--porcelain", "--untracked-files=no"))


def git_hash() -> str:
    """Short commit hash of the repository, with `-dirty` if tracked files have uncommitted changes."""
    return _git("rev-parse", "--short", "HEAD") + ("-dirty" if git_dirty() else "")


def json_safe(obj):
    """JSON-safe copy: NaN / inf -> None, numpy scalars -> Python, floats rounded to 6 decimals."""
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else round(float(obj), 6)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj
