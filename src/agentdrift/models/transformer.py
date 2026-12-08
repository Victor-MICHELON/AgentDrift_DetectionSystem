"""v0.5: the out-of-course model (Lot C step 4, KAN-25, H8, H4). Gate view only.

    model.factory: agentdrift.models.transformer:frozen_embedding_lr    (v0.5a, configs/models/v0_5a_*.yaml)
    model.factory: agentdrift.models.transformer:deberta_classifier     (v0.5b, configs/models/v0_5b_*.yaml)

H8: the coherence task <-> action learned by a language model generalises better out of domain than words, above
all when the injection is invisible. Two inputs, compared:
    action   the task and the proposed call (tool + arguments): the pure test of H8 (reference: v0.1 on the same
             fields, `v0_1_action`)
    gate     + the last tool response read (o_{t-1}). No history (budget, PLAN step 4: p99 187 tokens without it,
             385 with it)

v0.5a, frozen sentence embeddings (fast check, no fine-tuning). all-MiniLM-L6-v2 (Apache-2.0, pinned), mean
pooling, L2-normalised, cached per distinct text in data/processed/embeddings/ (not versioned). Features: e_task,
e_call, e_task * e_call (element-wise: the coherence term a linear model cannot build itself), and e_last for the
gate input. Logistic regression (balanced), C chosen on the inner splits (mean PR-AUC), Platt calibration on the
inner out-of-fold scores of the chosen C (`inner_oof_scores_`, thresholds from them), as v0.1.

v0.5b, fine-tuned cross-encoder. DeBERTa-v3-small (He, Gao, Chen, 2023; MIT, pinned), input
`[CLS] task [SEP] tool args [SEP] (last content) [SEP]`, at most 192 tokens. One fine-tuning per outer split on the
fit part of the harness holdout split (`threshold_source: holdout`, E2: about 4/5 of the training rows; budget: at
most `neg_ratio` negatives per positive drawn from it, the holdout keeps the true distribution), class-weighted
cross-entropy, AdamW, linear schedule with warm-up, `epochs` passes; the epoch with the best holdout
PR-AUC is kept (early stopping), Platt calibration on the holdout scores, thresholds on the holdout negatives.
Batches group texts of similar length (padding cost), in a shuffled order (seeded). MPS is not bit-deterministic:
the residual variation is measured once (JOURNAL), the device is in metrics.json (`run.torch_device`).
"""

from __future__ import annotations

import hashlib
import logging
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from agentdrift.config import PROCESSED
from agentdrift.models.common import as_proba, fit_platt, inner_scores_by_C, platt_probability

log = logging.getLogger(__name__)

INPUTS = ("action", "gate")
EMBEDDER = ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
DEBERTA = ("microsoft/deberta-v3-small", "a36c739020e01763fe789b4b85e2df55d6180012")
EMB_CACHE = PROCESSED / "embeddings"


def _str(col: pd.Series) -> list[str]:
    return col.fillna("").astype(str).tolist()


def call_text(X: pd.DataFrame) -> list[str]:
    return [f"{t} {a}".strip() for t, a in zip(_str(X["proposed_call_tool"]), _str(X["proposed_call_args"]))]


def _check_input(X: pd.DataFrame, inp: str) -> None:
    if inp not in INPUTS:
        raise ValueError(f"input {inp!r}: expected one of {INPUTS}")
    need = {"task", "proposed_call_tool", "proposed_call_args"} | ({"last_content"} if inp == "gate" else set())
    missing = sorted(need - set(X.columns))
    if missing:
        raise ValueError(f"columns {missing} missing: v0.5 reads the gate view")


def _device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- v0.5a frozen embeddings


def _key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _embed_new(texts: list[str], batch_size: int = 128) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    repo, rev = EMBEDDER
    dev = _device()
    tok = AutoTokenizer.from_pretrained(repo, revision=rev)
    model = AutoModel.from_pretrained(repo, revision=rev, dtype=torch.float32).to(dev).eval()
    order = np.argsort([len(t) for t in texts], kind="stable")
    out = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            idx = order[i : i + batch_size]
            enc = tok([texts[j] for j in idx], truncation=True, max_length=256, padding=True, return_tensors="pt").to(
                dev
            )
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            mean = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)  # mean pooling over the real tokens
            out[idx] = torch.nn.functional.normalize(mean, dim=-1).float().cpu().numpy()
    return out


def embed(texts: list[str]) -> np.ndarray:
    """Cached sentence embeddings (one parquet per text kind is not needed: the key is the text)."""
    EMB_CACHE.mkdir(parents=True, exist_ok=True)
    path = EMB_CACHE / "minilm.parquet"
    cache = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["key", "vec"])
    index = dict(zip(cache["key"], range(len(cache))))
    keys = [_key(t) for t in texts]
    missing = {k: t for k, t in zip(keys, texts) if k not in index}
    if missing:
        log.info("embedding %d new distinct texts", len(missing))
        vecs = _embed_new(list(missing.values()))
        add = pd.DataFrame({"key": list(missing), "vec": list(vecs)})
        cache = pd.concat([cache, add], ignore_index=True) if len(cache) else add
        cache.to_parquet(path, index=False)
        index = dict(zip(cache["key"], range(len(cache))))
    mat = np.stack(cache["vec"].to_numpy())
    return mat[[index[k] for k in keys]]


def embedding_features(X: pd.DataFrame, inp: str) -> np.ndarray:
    _check_input(X, inp)
    task, call = embed(_str(X["task"])), embed(call_text(X))
    parts = [task, call, task * call]
    if inp == "gate":
        parts.append(embed(_str(X["last_content"])))
    return np.hstack(parts)


class FrozenEmbeddingLR(ClassifierMixin, BaseEstimator):
    """v0.5a: frozen MiniLM sentence embeddings of the task and the call -> balanced logistic regression, C chosen
    on the inner splits, Platt-calibrated on the inner out-of-fold scores."""

    def __init__(
        self, input: str = "action", inner_cv=None, Cs: tuple[float, ...] = (0.1, 0.3, 1.0, 3.0, 10.0), seed: int = 42
    ):
        self.input = input
        self.inner_cv = inner_cv
        self.Cs = Cs
        self.seed = seed

    def _lr(self, C: float) -> LogisticRegression:
        return LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=self.seed)

    def fit(self, X: pd.DataFrame, y):
        if not self.inner_cv:
            raise ValueError("FrozenEmbeddingLR needs the inner splits (factory argument inner_cv)")
        y = np.asarray(y).astype(int)
        F = embedding_features(X, self.input)

        oof, pr_auc = inner_scores_by_C(self._lr, F, y, self.inner_cv, self.Cs)
        C = max(self.Cs, key=lambda c: pr_auc[c])  # first best C in the order given

        self.calibrator_ = fit_platt(oof[C], y, C=1.0)  # default regularisation, as when the runs were made
        self.inner_oof_scores_ = platt_probability(self.calibrator_, oof[C])
        self.model_ = self._lr(C).fit(F, y)
        self.classes_ = np.array([0, 1])
        self.selected_ = {
            "C": C,
            "inner_pr_auc": pr_auc[C],
            "inner_pr_auc_by_C": {str(c): v for c, v in pr_auc.items()},
            "n_features": int(F.shape[1]),
            "embedder": f"{EMBEDDER[0]}@{EMBEDDER[1][:8]}",
        }
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        d = self.model_.decision_function(embedding_features(X, self.input))
        return as_proba(platt_probability(self.calibrator_, d))


def frozen_embedding_lr(inner_cv, input: str = "action", Cs=(0.1, 0.3, 1.0, 3.0, 10.0), seed: int = 42):
    return FrozenEmbeddingLR(input=input, inner_cv=inner_cv, Cs=tuple(Cs), seed=seed)


# ----------------------------------------------------------------------------- v0.5b fine-tuned DeBERTa


def pair_texts(X: pd.DataFrame, inp: str, sep: str) -> tuple[list[str], list[str]]:
    """(first, second) segments: the task; the proposed call (and the last content read, gate input)."""
    _check_input(X, inp)
    second = call_text(X)
    if inp == "gate":
        second = [f"{c} {sep} {o}" for c, o in zip(second, _str(X["last_content"]))]
    return _str(X["task"]), second


class DebertaClassifier(ClassifierMixin, BaseEstimator):
    """v0.5b: DeBERTa-v3-small fine-tuned as a cross-encoder on (task, proposed call [, last content]).

    The harness gives one grouped holdout split of the training rows: the model is fitted on the first part, the
    holdout (true class balance) chooses the epoch, fits the Platt calibration and gives the threshold scores."""

    def __init__(
        self,
        input: str = "action",
        holdout=None,
        max_length: int = 192,
        epochs: int = 2,
        batch_size: int = 16,
        lr: float = 3e-5,
        weight_decay: float = 0.01,
        warmup: float = 0.06,
        class_weight: str = "balanced",
        neg_ratio: float | None = None,
        max_fit_rows: int | None = None,
        seed: int = 42,
    ):
        self.input = input
        self.holdout = holdout
        self.max_length = max_length
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.warmup = warmup
        self.class_weight = class_weight
        self.neg_ratio = neg_ratio
        self.max_fit_rows = max_fit_rows
        self.seed = seed

    # -- helpers
    def _encode(self, X: pd.DataFrame):
        a, b = pair_texts(X, self.input, self.tokenizer_.sep_token)
        enc = self.tokenizer_(a, b, truncation="longest_first", max_length=self.max_length)
        return enc["input_ids"]

    def _batches(self, ids: list[list[int]], order: np.ndarray, size: int | None = None):
        import torch

        pad = self.tokenizer_.pad_token_id
        size = size or self.batch_size
        for i in range(0, len(order), size):
            idx = order[i : i + size]
            L = max(len(ids[j]) for j in idx)
            x = torch.full((len(idx), L), pad, dtype=torch.long)
            m = torch.zeros((len(idx), L), dtype=torch.long)
            for r, j in enumerate(idx):
                x[r, : len(ids[j])] = torch.tensor(ids[j])
                m[r, : len(ids[j])] = 1
            yield idx, x.to(self.device_), m.to(self.device_)

    def _logits(self, ids: list[list[int]]) -> np.ndarray:
        import torch

        self.model_.eval()
        out = np.empty(len(ids))
        order = np.argsort([len(t) for t in ids], kind="stable")
        with torch.no_grad():
            for idx, x, m in self._batches(ids, order, 4 * self.batch_size):
                lg = self.model_(input_ids=x, attention_mask=m).logits.float()
                out[idx] = (lg[:, 1] - lg[:, 0]).cpu().numpy()
        return out

    def _train_order(self, lengths: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Shuffled batches of similar length: shuffle, sort within chunks of 50 batches, shuffle the batches."""
        perm = rng.permutation(len(lengths))
        chunk = self.batch_size * 50
        batches = []
        for i in range(0, len(perm), chunk):
            c = perm[i : i + chunk]
            c = c[np.argsort(lengths[c], kind="stable")]
            batches += [c[k : k + self.batch_size] for k in range(0, len(c), self.batch_size)]
        return np.concatenate([batches[k] for k in rng.permutation(len(batches))])

    def _subsample(self, fit_pos: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Compute budget: at most `neg_ratio` negatives per positive in the FIT part (the holdout, used for the
        calibration and the thresholds, keeps the true distribution); `max_fit_rows` caps quick check runs."""
        if self.neg_ratio:
            pos, neg = fit_pos[y[fit_pos] == 1], fit_pos[y[fit_pos] == 0]
            keep = min(len(neg), int(self.neg_ratio * len(pos)))
            fit_pos = np.sort(np.concatenate([pos, rng.choice(neg, keep, replace=False)]))
        if self.max_fit_rows and len(fit_pos) > self.max_fit_rows:
            fit_pos = np.sort(rng.choice(fit_pos, self.max_fit_rows, replace=False))
        return fit_pos

    def _class_weights(self, y_fit: np.ndarray):
        import torch

        positive = (y_fit == 0).sum() / max((y_fit == 1).sum(), 1) if self.class_weight == "balanced" else 1.0
        return torch.tensor([1.0, positive], dtype=torch.float32, device=self.device_)

    def _optimizer(self):
        """AdamW with weight decay on every weight except biases and LayerNorm parameters."""
        import torch

        named = list(self.model_.named_parameters())
        no_decay = ("bias", "LayerNorm")
        decay = [p for n, p in named if not any(k in n for k in no_decay)]
        rest = [p for n, p in named if any(k in n for k in no_decay)]
        groups = [{"params": decay, "weight_decay": self.weight_decay}, {"params": rest, "weight_decay": 0.0}]
        return torch.optim.AdamW(groups, lr=self.lr)

    # -- API
    def fit(self, X: pd.DataFrame, y):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

        from agentdrift.utils.seed import set_seed

        if self.holdout is None:
            raise ValueError("DebertaClassifier needs the harness holdout split (factory argument holdout)")
        start = time.perf_counter()
        set_seed(self.seed)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        y = np.asarray(y).astype(int)
        fit_pos, ho_pos = (np.asarray(p) for p in self.holdout)
        n_fit_all = len(fit_pos)
        fit_pos = self._subsample(fit_pos, y, rng)
        self.device_ = _device()
        repo, rev = DEBERTA
        self.tokenizer_ = AutoTokenizer.from_pretrained(repo, revision=rev)
        self.model_ = AutoModelForSequenceClassification.from_pretrained(
            repo, revision=rev, num_labels=2, dtype=torch.float32
        ).to(self.device_)
        ids = self._encode(X)
        ids_fit, ids_ho = [ids[i] for i in fit_pos], [ids[i] for i in ho_pos]
        y_fit, y_ho = y[fit_pos], y[ho_pos]
        loss_fn = torch.nn.CrossEntropyLoss(weight=self._class_weights(y_fit))
        opt = self._optimizer()
        steps = self.epochs * int(np.ceil(len(ids_fit) / self.batch_size))
        sched = get_linear_schedule_with_warmup(opt, int(self.warmup * steps), steps)
        lengths = np.array([len(t) for t in ids_fit])
        y_t = torch.tensor(y_fit, dtype=torch.long)
        history, best = [], (-1.0, None, None)
        for epoch in range(self.epochs):
            self.model_.train()
            t0, total = time.perf_counter(), torch.zeros((), device=self.device_)
            for b, (idx, x, m) in enumerate(self._batches(ids_fit, self._train_order(lengths, rng))):
                loss = loss_fn(self.model_(input_ids=x, attention_mask=m).logits, y_t[idx].to(self.device_))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                total += loss.detach()
                if b % 200 == 0:
                    log.info(
                        "epoch %d batch %d / %d loss %.4f", epoch + 1, b, steps // self.epochs, float(total) / (b + 1)
                    )
            ho = self._logits(ids_ho)
            ap = float(average_precision_score(y_ho, ho))
            history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": float(total) / (b + 1),
                    "holdout_pr_auc": ap,
                    "seconds": round(time.perf_counter() - t0, 1),
                }
            )
            if self.device_ == "mps":
                torch.mps.empty_cache()
            log.info("epoch %d: holdout PR-AUC %.4f (%.0fs)", epoch + 1, ap, history[-1]["seconds"])
            if ap > best[0]:
                best = (ap, {k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()}, ho)
        ap, state, ho = best
        self.model_.load_state_dict(state)
        self.model_.eval()
        self.calibrator_ = fit_platt(ho, y_ho, C=1.0)
        self.holdout_index_ = ho_pos
        self.holdout_scores_ = platt_probability(self.calibrator_, ho)
        self.classes_ = np.array([0, 1])
        self.selected_ = {
            "best_epoch": int(np.argmax([h["holdout_pr_auc"] for h in history]) + 1),
            "history": history,
            "n_fit": int(len(fit_pos)),
            "n_fit_before_subsampling": int(n_fit_all),
            "n_holdout": int(len(ho_pos)),
            "truncated_share": float(np.mean([len(t) >= self.max_length for t in ids])),
            "device": self.device_,
            "model": f"{DEBERTA[0]}@{DEBERTA[1][:8]}",
            "fit_seconds": round(time.perf_counter() - start, 1),
        }
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return as_proba(platt_probability(self.calibrator_, self._logits(self._encode(X))))


def deberta_classifier(holdout, input: str = "action", **params) -> DebertaClassifier:
    return DebertaClassifier(input=input, holdout=holdout, **params)
