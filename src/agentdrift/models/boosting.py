"""v0.3 boosting (Lot C, step 2, KAN-23; H4): gradient-boosted trees (LightGBM), two variants.

    model.factory: agentdrift.models.boosting:direct_boosting       v0.3a (configs/models/v0_3a_*.yaml)
    model.factory: agentdrift.models.boosting:stacked_boosting      v0.3b (configs/models/v0_3b_*.yaml)

v0.3a: trees directly on TF-IDF + word-free blocks (chi2 top-k), fixed parameters (`DirectBoosting`, end of file).
v0.3b: trees on the v0.1 text score + word-free blocks, tuned by Optuna (`StackedBoosting`, below).

Why "on the residual": in v0.2 the tree families lagged far behind the linear one (forest ~0.88 against 0.98,
JOURNAL 26/11), but they read a 64-128 dimension SVD projection of the words, not the words themselves; v0.3a
tests trees directly on the selected words. v0.3b leaves the words to the linear model, whose score
becomes ONE input of the booster, next to the word-free blocks (structure, provenance, injection cues). The trees
can then learn what the linear model cannot: interactions between "what was read" (text score) and "what the agent
has done / is about to do" (structure, provenance), the gap H1 found on delayed attacks of the gate.

`fit(X, y)` on the training part of an outer split, `inner_cv` its inner splits (by template or by domain, config
key `inner`, harness extension E1):
  1. text model (v0.1 recipe): TF-IDF per field + logistic regression (balanced); for each C of `Cs`, fit on each
     inner training part and score its inner validation part; C* = best mean inner PR-AUC. Its inner out-of-fold
     decision scores are the TEXT FEATURE of the training rows; the text model refitted with C* on all training rows
     gives the text feature of any other row.
  2. word-free blocks of the view (`blocks`, fixed per view from H1, not searched): dense, a few dozen columns.
  3. LightGBM tuned by Optuna (TPE, fixed seed, `n_trials` trials) on the same inner splits: objective = mean inner
     PR-AUC; each inner fit stops early on its inner validation part (`early_stopping` rounds), and the number of
     trees of the final model is the mean of the best iterations of the best trial. The text feature is constrained
     MONOTONE INCREASING (a higher text score never lowers the risk): the trees may only modulate it.
  4. the best trial's inner out-of-fold scores fit a Platt calibration; calibrated, they are `inner_oof_scores_`
     (thresholds, `threshold_source: estimator`). The final booster is refitted on all training rows.

Known optimism (inner selection only, never the outer estimate): the text feature of an inner TRAINING row is an
out-of-fold score whose text model saw the inner VALIDATION rows of the other splits; the inner PR-AUC used to pick
the booster is therefore slightly optimistic. The evaluated rows of the outer split are never seen by any fit.

`selected_`: C*, booster parameters, number of trees, inner PR-AUC of the text model alone and of the stack, trial
count, feature importances (gain) by block.
"""

from __future__ import annotations

import logging
import time
import warnings

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from scipy import sparse as sp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import average_precision_score
from sklearn.utils.validation import check_is_fitted

from agentdrift.features.provenance import InjectionCuesBlock, ProvenanceBlock
from agentdrift.features.structural import StructureBlock
from agentdrift.models.baselines import tfidf_logreg
from agentdrift.models.common import (
    PlattCalibrated,
    best_C,
    check_covered,
    fit_platt,
    inner_scores_by_C,
    platt_probability,
    train_early_stopped,
)

log = logging.getLogger(__name__)

TEXT_FEATURE = "text_score"
BLOCK_MAKERS = {"structure": StructureBlock, "provenance": ProvenanceBlock, "cues": InjectionCuesBlock}
# H1 (JOURNAL 26/11): structure / provenance helped the gate out of domain, never the scanner.
DEFAULT_BLOCKS = {"scanner": ("cues",), "gate": ("structure", "provenance", "cues")}


def lgb_params(p: dict, seed: int, n_jobs: int) -> dict:
    """LightGBM parameters: the searched or fixed values of `p`, plus the settings shared by every booster."""
    return {
        "objective": "binary",
        "learning_rate": p["learning_rate"],
        "num_leaves": p["num_leaves"],
        "min_child_samples": p["min_child_samples"],
        "feature_fraction": p["feature_fraction"],
        "bagging_fraction": p["bagging_fraction"],
        "bagging_freq": 1,
        "lambda_l2": p["lambda_l2"],
        "scale_pos_weight": p["scale_pos_weight"],
        "seed": seed,
        "deterministic": True,
        "force_col_wise": True,
        "num_threads": n_jobs,
        "verbosity": -1,
    }


def sample(trial: optuna.Trial, balanced: float) -> dict:
    """Search space of the v0.3b booster."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 7, 63, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 300, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
        "scale_pos_weight": trial.suggest_categorical("scale_pos_weight", [1.0, round(balanced, 3)]),
    }


# ----------------------------------------------------------------------------- v0.3b: stacked on the v0.1 score


class StackedBoosting(PlattCalibrated, ClassifierMixin, BaseEstimator):
    """v0.3b: v0.1 text score (inner out-of-fold) + word-free blocks -> LightGBM, tuned on the inner splits."""

    def __init__(
        self,
        view: str | None = None,
        inner_cv=None,
        memory: str | None = None,
        Cs: tuple[float, ...] = (0.3, 1.0, 3.0, 10.0),
        blocks: tuple[str, ...] | None = None,
        n_trials: int = 30,
        max_trees: int = 2000,
        early_stopping: int = 50,
        monotone_text: bool = True,
        text: dict | None = None,
        seed: int = 42,
        n_jobs: int = 8,
    ):
        self.view = view
        self.inner_cv = inner_cv
        self.memory = memory
        self.Cs = Cs
        self.blocks = blocks
        self.n_trials = n_trials
        self.max_trees = max_trees
        self.early_stopping = early_stopping
        self.monotone_text = monotone_text
        self.text = text
        self.seed = seed
        self.n_jobs = n_jobs

    # -------------------------------------------------------------------- features

    def _blocks(self) -> tuple[str, ...]:
        blocks = tuple(self.blocks) if self.blocks is not None else DEFAULT_BLOCKS[self.view]
        unknown = set(blocks) - set(BLOCK_MAKERS)
        if unknown:
            raise ValueError(f"unknown blocks {sorted(unknown)}: expected a subset of {sorted(BLOCK_MAKERS)}")
        if "provenance" in blocks and self.view != "gate":
            raise ValueError("the provenance block exists for the gate view only")
        return blocks

    def _block_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        """Word-free blocks as a dense named frame. Deterministic per row: nothing fitted (L2)."""
        parts = []
        for name in self._blocks():
            block = BLOCK_MAKERS[name](self.view).fit(X.head(1))
            m = block.transform(X)
            dense = m.toarray() if sp.issparse(m) else m
            parts.append(pd.DataFrame(dense, columns=block.feature_names_, index=X.index))
        return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=X.index)

    def _stack(self, text_score: np.ndarray, blocks: pd.DataFrame) -> pd.DataFrame:
        text = pd.DataFrame({TEXT_FEATURE: text_score}, index=blocks.index)
        return pd.concat([text, blocks], axis=1)

    def _text_model(self, C: float):
        return tfidf_logreg(self.view, self.memory, C, "balanced", 2000, self.text)

    # -------------------------------------------------------------------- booster

    def _booster_params(self, p: dict, columns: list[str]) -> dict:
        params = lgb_params(p, self.seed, self.n_jobs)
        if self.monotone_text:  # a higher text score never lowers the risk: the trees may only modulate it
            params["monotone_constraints"] = [1 if c == TEXT_FEATURE else 0 for c in columns]
        return params

    def _inner_boost(self, p: dict, Z: pd.DataFrame, y: np.ndarray) -> tuple[np.ndarray, list[float], list[int]]:
        """Inner out-of-fold booster scores of parameters `p`, the inner PR-AUC and best iteration of each split."""
        oof, pr_aucs, iterations = np.full(len(y), np.nan), [], []
        params = self._booster_params(p, list(Z.columns))
        for itr, iva in self.inner_cv:
            oof[iva], n_trees = train_early_stopped(
                params, Z.iloc[itr], y[itr], Z.iloc[iva], y[iva], self.max_trees, self.early_stopping
            )
            pr_aucs.append(average_precision_score(y[iva], oof[iva]))
            iterations.append(n_trees)
        return oof, pr_aucs, iterations

    def _search_booster(self, Z: pd.DataFrame, y: np.ndarray) -> tuple[optuna.Study, np.ndarray, list[int]]:
        """Optuna search of the booster on the inner splits. Returns the study, and the inner out-of-fold scores and
        best iterations of its best trial."""
        balanced = float((y == 0).sum() / max((y == 1).sum(), 1))
        results: dict[int, tuple] = {}

        def objective(trial: optuna.Trial) -> float:
            oof, pr_aucs, iterations = self._inner_boost(sample(trial, balanced), Z, y)
            results[trial.number] = (oof, iterations)
            return float(np.mean(pr_aucs))

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=self.seed))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            study.optimize(objective, n_trials=self.n_trials)
        oof, iterations = results[study.best_trial.number]
        return study, oof, iterations

    # -------------------------------------------------------------------- fit / predict

    def fit(self, X: pd.DataFrame, y):
        if not self.inner_cv:
            raise ValueError("StackedBoosting needs the inner splits of its training rows (`inner_cv`)")
        start = time.perf_counter()
        y = np.asarray(y).astype(int)

        # 1. text model: C* and the inner out-of-fold text scores (the text feature of the training rows)
        oof_text, text_pr_auc = inner_scores_by_C(self._text_model, X, y, self.inner_cv, self.Cs)
        self.C_ = best_C(text_pr_auc, self.Cs)
        check_covered(oof_text[self.C_])
        self.text_model_ = self._text_model(self.C_).fit(X, y)

        # 2. stacked features of the training rows
        Z = self._stack(oof_text[self.C_], self._block_frame(X))
        self.columns_ = list(Z.columns)

        # 3. booster search on the inner splits
        study, oof, iterations = self._search_booster(Z, y)
        self.params_ = dict(study.best_trial.params)
        self.n_trees_ = max(1, int(round(np.mean(iterations))))

        # 4. calibration on the best trial's inner out-of-fold scores, then the final booster on all rows
        self.calibrator_ = fit_platt(oof, y)
        self.inner_oof_scores_ = platt_probability(self.calibrator_, oof)
        params = self._booster_params(self.params_, self.columns_)
        self.booster_ = lgb.train(params, lgb.Dataset(Z, y), num_boost_round=self.n_trees_)
        self.classes_ = np.array([0, 1])

        self.selected_ = {
            "C": self.C_,
            "text_inner_pr_auc": text_pr_auc[self.C_],
            "stack_inner_pr_auc": float(study.best_value),
            "booster": self.params_,
            "n_trees": self.n_trees_,
            "blocks": list(self._blocks()),
            "trials": len(study.trials),
            "gain_share_by_block": self._gain_share_by_block(),
            "seconds": round(time.perf_counter() - start, 1),
        }
        log.info(
            "v0.3b %s: C=%s, text %.4f -> stack %.4f, %d trees (%.0fs)",
            self.view,
            self.C_,
            text_pr_auc[self.C_],
            study.best_value,
            self.n_trees_,
            self.selected_["seconds"],
        )
        return self

    def _gain_share_by_block(self) -> dict:
        gain = pd.Series(self.booster_.feature_importance("gain"), index=self.columns_)
        by_block = gain.groupby(lambda c: c if c == TEXT_FEATURE else c.split("__")[0]).sum()
        return (by_block / by_block.sum()).round(4).to_dict()

    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "booster_")
        Z = self._stack(self.text_model_.decision_function(X), self._block_frame(X))[self.columns_]
        return self.booster_.predict(Z, raw_score=True)


def stacked_boosting(
    view: str,
    inner_cv,
    memory: str | None = None,
    Cs: tuple[float, ...] = (0.3, 1.0, 3.0, 10.0),
    blocks: tuple[str, ...] | None = None,
    n_trials: int = 30,
    max_trees: int = 2000,
    early_stopping: int = 50,
    monotone_text: bool = True,
    text: dict | None = None,
    seed: int = 42,
    n_jobs: int = 8,
) -> StackedBoosting:
    return StackedBoosting(
        view=view,
        inner_cv=inner_cv,
        memory=memory,
        Cs=tuple(Cs),
        blocks=None if blocks is None else tuple(blocks),
        n_trials=n_trials,
        max_trees=max_trees,
        early_stopping=early_stopping,
        monotone_text=monotone_text,
        text=text,
        seed=seed,
        n_jobs=n_jobs,
    )


# ----------------------------------------------------------------------------- v0.3a: trees directly on the words

# Fixed booster for v0.3a (no search: one LightGBM fit on 20 k sparse columns takes ~30 s, an Optuna search inside
# every outer split would take ~25 min per split, JOURNAL 27/11). Usual defaults for sparse text: column subsampling
# 0.5 (each tree sees half of the words), moderate leaves, small learning rate with early stopping.
DIRECT_PARAMS = {
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "feature_fraction": 0.5,
    "bagging_fraction": 0.8,
    "lambda_l2": 1.0,
    "scale_pos_weight": 1.0,
}
DIRECT_BLOCKS = {"scanner": ("text", "cues"), "gate": ("text", "structure", "provenance", "cues")}


class DirectBoosting(PlattCalibrated, ClassifierMixin, BaseEstimator):
    """v0.3a: TF-IDF per field + word-free blocks -> chi2 top-k -> LightGBM with fixed parameters.

    fit: for each inner split, the features (TF-IDF vocabulary, scaling, chi2 selection) are fitted on the inner
    training part only, the booster stops early on the inner validation part: inner out-of-fold scores (Platt
    calibration, `inner_oof_scores_` for the thresholds) and best iterations. The final pipeline is refitted on all
    training rows with the mean best iteration as number of trees."""

    def __init__(
        self,
        view: str | None = None,
        inner_cv=None,
        blocks: tuple[str, ...] | None = None,
        k: int = 20_000,
        params: dict | None = None,
        max_trees: int = 3000,
        early_stopping: int = 100,
        text: dict | None = None,
        seed: int = 42,
        n_jobs: int = 8,
        drop: tuple[str, ...] = (),
    ):
        self.view = view
        self.inner_cv = inner_cv
        self.blocks = blocks
        self.k = k
        self.params = params
        self.max_trees = max_trees
        self.early_stopping = early_stopping
        self.text = text
        self.seed = seed
        self.n_jobs = n_jobs
        self.drop = drop

    def _blocks(self) -> tuple[str, ...]:
        """Blocks of the view minus `drop` (ablations of the word-free blocks, Lot D axis 1; empty = v0.3a)."""
        blocks = tuple(self.blocks) if self.blocks is not None else DIRECT_BLOCKS[self.view]
        unknown = set(self.drop) - {"structure", "provenance", "cues", "text"}
        if unknown:
            raise ValueError(f"unknown blocks to drop: {sorted(unknown)}")
        kept = tuple(b for b in blocks if b not in set(self.drop))
        if not kept:
            raise ValueError("dropping every block leaves no input")
        return kept

    def _features(self):
        from sklearn.pipeline import Pipeline

        from agentdrift.models.automl import TEXT_CONFIGS, TopKChi2, features

        text = self.text or TEXT_CONFIGS["word12_min2"]
        return Pipeline(
            [
                ("features", features(self.view, self._blocks(), text)),
                ("select", TopKChi2(self.k)),
            ]
        )

    def _params(self) -> dict:
        return lgb_params({**DIRECT_PARAMS, **(self.params or {})}, self.seed, self.n_jobs)

    def _matrix(self, features, X: pd.DataFrame) -> np.ndarray:
        return features.transform(X).astype(np.float32)

    def fit(self, X: pd.DataFrame, y):
        if not self.inner_cv:
            raise ValueError("DirectBoosting needs the inner splits of its training rows (`inner_cv`)")
        start = time.perf_counter()
        y = np.asarray(y).astype(int)

        # 1. inner splits: features fitted on the inner training part, early stopping on the validation part
        oof, iterations, pr_aucs = np.full(len(y), np.nan), [], []
        for itr, iva in self.inner_cv:
            f = self._features().fit(X.iloc[itr], y[itr])
            oof[iva], n_trees = train_early_stopped(
                self._params(),
                self._matrix(f, X.iloc[itr]),
                y[itr],
                self._matrix(f, X.iloc[iva]),
                y[iva],
                self.max_trees,
                self.early_stopping,
            )
            iterations.append(n_trees)
            pr_aucs.append(average_precision_score(y[iva], oof[iva]))
        check_covered(oof)

        # 2. calibration on the inner out-of-fold scores
        self.calibrator_ = fit_platt(oof, y)
        self.inner_oof_scores_ = platt_probability(self.calibrator_, oof)

        # 3. final pipeline on all training rows, with the mean best number of trees
        self.n_trees_ = max(1, int(round(np.mean(iterations))))
        self.features_ = self._features().fit(X, y)
        train = lgb.Dataset(self._matrix(self.features_, X), y)
        self.booster_ = lgb.train(self._params(), train, num_boost_round=self.n_trees_)
        self.classes_ = np.array([0, 1])

        self.selected_ = {
            "n_trees": self.n_trees_,
            "inner_best_iterations": iterations,
            "inner_pr_auc": float(np.mean(pr_aucs)),
            "k": self.k,
            "blocks": list(self._blocks()),
            "seconds": round(time.perf_counter() - start, 1),
        }
        log.info(
            "v0.3a %s: inner PR-AUC %.4f, %d trees (%.0fs)",
            self.view,
            np.mean(pr_aucs),
            self.n_trees_,
            self.selected_["seconds"],
        )
        return self

    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        check_is_fitted(self, "booster_")
        return self.booster_.predict(self._matrix(self.features_, X), raw_score=True)


def direct_boosting(
    view: str,
    inner_cv,
    blocks: tuple[str, ...] | None = None,
    k: int = 20_000,
    params: dict | None = None,
    max_trees: int = 3000,
    early_stopping: int = 100,
    text: dict | None = None,
    seed: int = 42,
    n_jobs: int = 8,
    drop: tuple[str, ...] | list[str] = (),
) -> DirectBoosting:
    return DirectBoosting(
        view=view,
        inner_cv=inner_cv,
        blocks=None if blocks is None else tuple(blocks),
        k=k,
        params=params,
        max_trees=max_trees,
        early_stopping=early_stopping,
        text=text,
        seed=seed,
        n_jobs=n_jobs,
        drop=tuple(drop),
    )
