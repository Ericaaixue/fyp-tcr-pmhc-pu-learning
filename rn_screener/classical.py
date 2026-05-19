"""Classical reliable-negative screening method implementations."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import LinearSVC, SVC

from rn_screener.base import BaseRNScreener
from rn_screener.utils import (
    as_numpy_matrix,
    ensure_same_feature_count,
    lowest_score_indices,
    positive_likeness_from_estimator,
    stack_rows,
)


def _default_logistic(max_iter: int = 1000) -> LogisticRegression:
    """Return the default logistic model used by classical screeners."""
    return LogisticRegression(max_iter=max_iter, solver="lbfgs")


class SpyScreener(BaseRNScreener):
    """Implement the spy-method RN screener."""
    method_name = "spy"

    def __init__(
        self,
        spy_ratio: float = 0.1,
        spy_quantile: float = 0.05,
        base_estimator: Any | None = None,
        random_state: int | None = 42,
    ) -> None:
        super().__init__(random_state=random_state)
        if not 0 < spy_ratio < 1:
            raise ValueError("spy_ratio must be in the interval (0, 1).")
        if not 0 < spy_quantile <= 1:
            raise ValueError("spy_quantile must be in the interval (0, 1].")
        self.spy_ratio = spy_ratio
        self.spy_quantile = spy_quantile
        self.base_estimator = base_estimator if base_estimator is not None else _default_logistic()

    def fit(self, x_pos: Any, x_unlabeled: Any) -> "SpyScreener":
        x_pos, x_unlabeled = self._prepare_fit_data(x_pos, x_unlabeled)
        if x_pos.shape[0] < 2:
            raise ValueError("Spy requires at least two positive rows.")

        spy_count = max(1, int(np.floor(x_pos.shape[0] * self.spy_ratio)))
        spy_count = min(spy_count, x_pos.shape[0] - 1)
        spy_indices = self.rng_.choice(x_pos.shape[0], size=spy_count, replace=False)
        train_pos_mask = np.ones(x_pos.shape[0], dtype=bool)
        train_pos_mask[spy_indices] = False

        x_train_pos = x_pos[train_pos_mask]
        x_spy = x_pos[spy_indices]
        x_train = stack_rows(x_train_pos, x_unlabeled, x_spy)
        y_train = np.concatenate(
            [
                np.ones(x_train_pos.shape[0], dtype=np.int8),
                np.zeros(x_unlabeled.shape[0] + x_spy.shape[0], dtype=np.int8),
            ]
        )

        self.estimator_ = clone(self.base_estimator)
        self.estimator_.fit(x_train, y_train)
        self.spy_scores_ = positive_likeness_from_estimator(self.estimator_, x_spy)
        self.unlabeled_scores_ = positive_likeness_from_estimator(self.estimator_, x_unlabeled)
        self.spy_threshold_ = float(np.quantile(self.spy_scores_, self.spy_quantile))
        self.diagnostics_ = {
            "spy_count": int(spy_count),
            "spy_threshold": self.spy_threshold_,
            "threshold_rn_candidates": int(np.sum(self.unlabeled_scores_ <= self.spy_threshold_)),
        }
        self.fitted_ = True
        return self

    def score_unlabeled(self, x_unlabeled: Any | None = None) -> np.ndarray:
        self._require_fit()
        if x_unlabeled is None:
            return self.unlabeled_scores_.copy()
        x_query = as_numpy_matrix(x_unlabeled, "X_unlabeled")
        ensure_same_feature_count(self.x_unlabeled_fit_, x_query)
        return positive_likeness_from_estimator(self.estimator_, x_query)


class RocchioSVMScreener(BaseRNScreener):
    """Implement Rocchio-style RN selection with optional SVM refinement."""
    method_name = "rocchio_svm"

    def __init__(
        self,
        initial_rn_ratio: float = 0.1,
        metric: str = "euclidean",
        refine_with_svm: bool = True,
        svm_kernel: str = "linear",
        svm_c: float = 1.0,
        svm_gamma: str | float = "scale",
        class_weight: dict[int, float] | None = None,
        random_state: int | None = 42,
        max_iter: int = 5000,
    ) -> None:
        super().__init__(random_state=random_state)
        if not 0 < initial_rn_ratio <= 1:
            raise ValueError("initial_rn_ratio must be in the interval (0, 1].")
        self.initial_rn_ratio = initial_rn_ratio
        self.metric = metric
        self.refine_with_svm = refine_with_svm
        self.svm_kernel = svm_kernel
        self.svm_c = svm_c
        self.svm_gamma = svm_gamma
        self.class_weight = class_weight
        self.max_iter = max_iter

    def _distance_score(self, x: Any) -> np.ndarray:
        distances = pairwise_distances(x, self.positive_centroid_, metric=self.metric).ravel()
        return -distances.astype(np.float32)

    def _make_svm(self) -> LinearSVC | SVC:
        if self.svm_kernel == "linear":
            return LinearSVC(
                C=self.svm_c,
                class_weight=self.class_weight,
                random_state=self.random_state,
                max_iter=self.max_iter,
            )
        return SVC(
            C=self.svm_c,
            kernel=self.svm_kernel,
            gamma=self.svm_gamma,
            class_weight=self.class_weight,
            random_state=self.random_state,
        )

    def fit(self, x_pos: Any, x_unlabeled: Any) -> "RocchioSVMScreener":
        x_pos, x_unlabeled = self._prepare_fit_data(x_pos, x_unlabeled)
        self.positive_centroid_ = np.asarray(x_pos.mean(axis=0)).reshape(1, -1)
        self.rocchio_scores_ = self._distance_score(x_unlabeled)

        initial_count = max(1, int(np.ceil(x_unlabeled.shape[0] * self.initial_rn_ratio)))
        initial_indices = lowest_score_indices(self.rocchio_scores_, initial_count)
        self.initial_rn_indices_ = initial_indices

        if self.refine_with_svm:
            x_initial_rn = x_unlabeled[initial_indices]
            x_train = stack_rows(x_pos, x_initial_rn)
            y_train = np.concatenate(
                [np.ones(x_pos.shape[0], dtype=np.int8), np.zeros(x_initial_rn.shape[0], dtype=np.int8)]
            )
            self.svm_ = self._make_svm()
            self.svm_.fit(x_train, y_train)
            self.refined_scores_ = np.asarray(self.svm_.decision_function(x_unlabeled), dtype=np.float32)
            self.unlabeled_scores_ = self.refined_scores_
        else:
            self.svm_ = None
            self.refined_scores_ = None
            self.unlabeled_scores_ = self.rocchio_scores_

        self.diagnostics_ = {
            "initial_rn_count": int(initial_count),
            "used_svm_refinement": bool(self.refine_with_svm),
        }
        self.fitted_ = True
        return self

    def score_unlabeled(self, x_unlabeled: Any | None = None) -> np.ndarray:
        self._require_fit()
        if x_unlabeled is None:
            return self.unlabeled_scores_.copy()
        x_query = as_numpy_matrix(x_unlabeled, "X_unlabeled")
        ensure_same_feature_count(self.x_unlabeled_fit_, x_query)
        if self.refine_with_svm and self.svm_ is not None:
            return np.asarray(self.svm_.decision_function(x_query), dtype=np.float32)
        return self._distance_score(x_query)

    def score_rocchio_distance(self, x_unlabeled: Any | None = None) -> np.ndarray:
        self._require_fit()
        if x_unlabeled is None:
            return self.rocchio_scores_.copy()
        x_query = as_numpy_matrix(x_unlabeled, "X_unlabeled")
        ensure_same_feature_count(self.x_unlabeled_fit_, x_query)
        return self._distance_score(x_query)


class KNNDistanceRNScreener(BaseRNScreener):
    method_name = "knn_distance"

    def __init__(
        self,
        k: int = 5,
        score_mode: str = "mean",
        metric: str = "euclidean",
        positive_sample_size: int | None = None,
        random_state: int | None = 42,
    ) -> None:
        super().__init__(random_state=random_state)
        if k <= 0:
            raise ValueError("k must be positive.")
        if score_mode not in {"nearest", "mean"}:
            raise ValueError("score_mode must be 'nearest' or 'mean'.")
        self.k = k
        self.score_mode = score_mode
        self.metric = metric
        self.positive_sample_size = positive_sample_size

    def fit(self, x_pos: Any, x_unlabeled: Any) -> "KNNDistanceRNScreener":
        x_pos, x_unlabeled = self._prepare_fit_data(x_pos, x_unlabeled)
        if self.positive_sample_size is not None and x_pos.shape[0] > self.positive_sample_size:
            sampled = self.rng_.choice(x_pos.shape[0], size=self.positive_sample_size, replace=False)
            x_reference = x_pos[sampled]
        else:
            sampled = None
            x_reference = x_pos
        self.n_reference_ = int(x_reference.shape[0])
        self.reference_sample_indices_ = sampled
        self.n_neighbors_ = min(self.k, x_reference.shape[0])
        self.neighbor_model_ = NearestNeighbors(n_neighbors=self.n_neighbors_, metric=self.metric)
        self.neighbor_model_.fit(x_reference)
        self.fitted_ = True
        self.unlabeled_scores_ = self.score_unlabeled(x_unlabeled)
        self.diagnostics_ = {
            "positive_reference_rows": self.n_reference_,
            "used_positive_reference_sampling": sampled is not None,
        }
        return self

    def score_unlabeled(self, x_unlabeled: Any | None = None) -> np.ndarray:
        if not hasattr(self, "neighbor_model_"):
            self._require_fit()
        x_query = self.x_unlabeled_fit_ if x_unlabeled is None else as_numpy_matrix(x_unlabeled, "X_unlabeled")
        ensure_same_feature_count(self.x_unlabeled_fit_, x_query)
        distances, _ = self.neighbor_model_.kneighbors(x_query)
        if self.score_mode == "nearest":
            distance_score = distances[:, 0]
        else:
            distance_score = distances.mean(axis=1)
        return (-distance_score).astype(np.float32)


class BiasedSVMScreener(BaseRNScreener):
    method_name = "biased_svm"

    def __init__(
        self,
        kernel: str = "linear",
        c: float = 1.0,
        gamma: str | float = "scale",
        positive_weight: float = 1.0,
        unlabeled_weight: float = 0.2,
        random_state: int | None = 42,
        max_iter: int = 5000,
    ) -> None:
        super().__init__(random_state=random_state)
        self.kernel = kernel
        self.c = c
        self.gamma = gamma
        self.positive_weight = positive_weight
        self.unlabeled_weight = unlabeled_weight
        self.max_iter = max_iter

    def fit(self, x_pos: Any, x_unlabeled: Any) -> "BiasedSVMScreener":
        x_pos, x_unlabeled = self._prepare_fit_data(x_pos, x_unlabeled)
        x_train = stack_rows(x_pos, x_unlabeled)
        y_train = np.concatenate([np.ones(x_pos.shape[0], dtype=np.int8), np.zeros(x_unlabeled.shape[0], dtype=np.int8)])
        class_weight = {1: self.positive_weight, 0: self.unlabeled_weight}
        if self.kernel == "linear":
            self.model_ = LinearSVC(
                C=self.c,
                class_weight=class_weight,
                random_state=self.random_state,
                max_iter=self.max_iter,
            )
        else:
            self.model_ = SVC(
                C=self.c,
                kernel=self.kernel,
                gamma=self.gamma,
                class_weight=class_weight,
                random_state=self.random_state,
            )
        self.model_.fit(x_train, y_train)
        self.unlabeled_scores_ = np.asarray(self.model_.decision_function(x_unlabeled), dtype=np.float32)
        self.fitted_ = True
        return self

    def score_unlabeled(self, x_unlabeled: Any | None = None) -> np.ndarray:
        self._require_fit()
        x_query = self.x_unlabeled_fit_ if x_unlabeled is None else as_numpy_matrix(x_unlabeled, "X_unlabeled")
        ensure_same_feature_count(self.x_unlabeled_fit_, x_query)
        return np.asarray(self.model_.decision_function(x_query), dtype=np.float32)


class WeightedLogisticRegressionScreener(BaseRNScreener):
    method_name = "weighted_logistic"

    def __init__(
        self,
        positive_weight: float = 1.0,
        unlabeled_weight: float = 0.2,
        c: float = 1.0,
        max_iter: int = 1000,
        use_probability: bool = True,
        random_state: int | None = 42,
    ) -> None:
        super().__init__(random_state=random_state)
        self.positive_weight = positive_weight
        self.unlabeled_weight = unlabeled_weight
        self.c = c
        self.max_iter = max_iter
        self.use_probability = use_probability

    def fit(self, x_pos: Any, x_unlabeled: Any) -> "WeightedLogisticRegressionScreener":
        x_pos, x_unlabeled = self._prepare_fit_data(x_pos, x_unlabeled)
        x_train = stack_rows(x_pos, x_unlabeled)
        y_train = np.concatenate([np.ones(x_pos.shape[0], dtype=np.int8), np.zeros(x_unlabeled.shape[0], dtype=np.int8)])
        sample_weight = np.concatenate(
            [
                np.full(x_pos.shape[0], self.positive_weight, dtype=np.float32),
                np.full(x_unlabeled.shape[0], self.unlabeled_weight, dtype=np.float32),
            ]
        )
        self.model_ = LogisticRegression(C=self.c, max_iter=self.max_iter, solver="lbfgs", random_state=self.random_state)
        self.model_.fit(x_train, y_train, sample_weight=sample_weight)
        self.fitted_ = True
        self.unlabeled_scores_ = self.score_unlabeled(x_unlabeled)
        return self

    def score_unlabeled(self, x_unlabeled: Any | None = None) -> np.ndarray:
        self._require_fit()
        x_query = self.x_unlabeled_fit_ if x_unlabeled is None else as_numpy_matrix(x_unlabeled, "X_unlabeled")
        ensure_same_feature_count(self.x_unlabeled_fit_, x_query)
        if self.use_probability:
            return positive_likeness_from_estimator(self.model_, x_query)
        return np.asarray(self.model_.decision_function(x_query), dtype=np.float32)
