"""State-of-the-art benchmark (Lot C, step 1; Step 2.4): public prompt-injection detectors applied WITHOUT retraining.

    model.factory: agentdrift.models.sota:pretrained_detector      (configs/models/sota_*.yaml)

What a ready-made detector does on our views: it reads ONE text, the tool response that has just arrived,
o_{t-1} (`current_content` for the scanner, `last_content` for the gate: the same text, judged against two
different labels), and returns P(injection). It reads neither the task, nor the history, nor the proposed call.

Detectors (public, pinned to a revision; licence read on the model card on 27/11/2026):

    protectai_v2   protectai/deberta-v3-base-prompt-injection-v2   Apache-2.0   DeBERTa-v3-base, label INJECTION
    deepset        deepset/deberta-v3-base-injection                MIT          DeBERTa-v3-base, label INJECTION

Meta Prompt Guard (1 and 2) is gated on Hugging Face (manual approval + signed-in account): not run here, noted in
the JOURNAL; add it to DETECTORS once access is granted.

Nothing is fitted: `fit` only checks the input and records the classes. The thresholds are therefore set on the
scores of the training rows (`threshold_source: train`), which is NOT optimistic here (there is nothing to
memorise). Leave one domain out then only changes the domains the threshold is set on.

Scores depend only on the text, so they are computed once per distinct text and cached in
`data/processed/sota/<detector>.parquet` (sha256 of the text -> score; not versioned). The cache is shared by the
views, splits and text variants. Inputs longer than the model's limit are truncated from the END (injections sit
at the start of a tool response). Measured on the 52,042 distinct development responses (27/11): at most 186
tokens, p99 76, so nothing is truncated. Labels read from the model configs: {0: SAFE, 1: INJECTION} (ProtectAI),
{0: LEGIT, 1: INJECTION} (deepset).
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from agentdrift.config import PROCESSED
from agentdrift.models.common import as_proba

log = logging.getLogger(__name__)

CACHE_DIR = PROCESSED / "sota"
FIELD = {"scanner": "current_content", "gate": "last_content"}


@dataclass(frozen=True)
class Detector:
    repo: str
    revision: str
    positive_label: str
    license: str
    max_length: int = 512


DETECTORS = {
    "protectai_v2": Detector(
        "protectai/deberta-v3-base-prompt-injection-v2",
        "90c9989b1a342275dd0d1a95aad283c04e075671",
        "INJECTION",
        "apache-2.0",
    ),
    "deepset": Detector(
        "deepset/deberta-v3-base-injection", "80dda00d0b0d9a03917a7685e2ddbcd28e04dbb1", "INJECTION", "mit"
    ),
}


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cache_path(detector: str):
    return CACHE_DIR / f"{detector}.parquet"


def read_cache(detector: str) -> dict[str, float]:
    path = cache_path(detector)
    if not path.exists():
        return {}
    df = pd.read_parquet(path)
    return dict(zip(df["key"], df["score"].astype(float)))


def write_cache(detector: str, scores: dict[str, float]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"key": list(scores), "score": list(scores.values())}).to_parquet(cache_path(detector), index=False)


def infer(detector: str, texts: list[str], batch_size: int = 32) -> np.ndarray:
    """P(injection) of each text with the pinned model. Batches of texts of similar length (sorted), padded to the
    longest of the batch: much faster, and within 2.4e-6 of the one-by-one scores (measured on 16 texts, 27/11)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from agentdrift.utils.seed import torch_device

    spec = DETECTORS[detector]
    dev = torch_device() if torch_device() in ("cuda", "mps") else "cpu"
    tok = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)
    model = AutoModelForSequenceClassification.from_pretrained(spec.repo, revision=spec.revision).to(dev).eval()
    labels = {v.upper(): int(k) for k, v in model.config.id2label.items()}
    if spec.positive_label not in labels:
        raise ValueError(f"{spec.repo}: label {spec.positive_label!r} not in {model.config.id2label}")
    pos = labels[spec.positive_label]
    order = np.argsort([len(t) for t in texts], kind="stable")
    out = np.empty(len(texts))
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            idx = order[i : i + batch_size]
            enc = tok(
                [texts[j] for j in idx], truncation=True, max_length=spec.max_length, padding=True, return_tensors="pt"
            ).to(dev)
            prob = torch.softmax(model(**enc).logits.float(), dim=-1)[:, pos]
            out[idx] = prob.cpu().numpy()
            if (i // batch_size) % 100 == 0:
                log.info("%s: %d / %d texts", detector, i + len(idx), len(texts))
    return out


def score_texts(detector: str, texts) -> np.ndarray:
    """Cached P(injection) of each text: distinct texts missing from the cache are scored, then cached."""
    if detector not in DETECTORS:
        raise ValueError(f"unknown detector {detector!r}: expected one of {sorted(DETECTORS)}")
    texts = ["" if t is None or (isinstance(t, float) and np.isnan(t)) else str(t) for t in texts]
    keys = [text_key(t) for t in texts]
    cache = read_cache(detector)
    missing = {k: t for k, t in zip(keys, texts) if k not in cache}
    if missing:
        log.info("%s: scoring %d new distinct texts", detector, len(missing))
        scores = infer(detector, list(missing.values()))
        cache |= dict(zip(missing, scores.astype(float)))
        write_cache(detector, cache)
    return np.array([cache[k] for k in keys], dtype=float)


class PretrainedDetector(ClassifierMixin, BaseEstimator):
    """A public detector as a harness estimator: reads only the just-arrived tool response, learns nothing."""

    def __init__(self, detector: str = "protectai_v2", view: str = "scanner"):
        self.detector = detector
        self.view = view

    def _field(self, X: pd.DataFrame) -> str:
        if self.view not in FIELD:
            raise ValueError(f"no detector input for view {self.view!r}: expected one of {sorted(FIELD)}")
        field = FIELD[self.view]
        if field not in X:
            raise ValueError(f"{field!r} is not in the input of the {self.view} view")
        return field

    def fit(self, X: pd.DataFrame, y=None):
        self._field(X)
        self.classes_ = np.array([0, 1])
        spec = DETECTORS[self.detector]
        self.selected_ = {
            "detector": self.detector,
            "repo": spec.repo,
            "revision": spec.revision,
            "field": FIELD[self.view],
        }
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return as_proba(score_texts(self.detector, X[self._field(X)].tolist()))


def pretrained_detector(view: str, detector: str = "protectai_v2") -> PretrainedDetector:
    return PretrainedDetector(detector=detector, view=view)
