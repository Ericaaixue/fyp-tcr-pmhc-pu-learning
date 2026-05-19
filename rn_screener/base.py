"""Base abstractions shared by all reliable-negative screening methods."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from rn_screener.utils import (
    as_numpy_matrix,
    ensure_same_feature_count,
    lowest_score_indices,
    score_frame,
    validate_ratio_or_count,
)


@dataclass(frozen=True)
class RNSelection:
    """Store one RN selection result and the optional exported table."""
    indices: np.ndarray
    scores: np.ndarray
    threshold: float
    table: pd.DataFrame | None


class BaseRNScreener(ABC):
    """Base interface for reliable-negative screening.

    Lower rn_score means less positive-like and therefore more suitable as RN.
    """

    method_name = "base"

    def __init__(self, random_state: int | None = 42) -> None:
        self.random_state = random_state
        self.rng_ = np.random.default_rng(random_state)
        self.fitted_ = False
        self.x_unlabeled_fit_: Any | None = None
        self.diagnostics_: dict[str, Any] = {}

    def _prepare_fit_data(self, x_pos: Any, x_unlabeled: Any) -> tuple[Any, Any]:
        x_pos_matrix = as_numpy_matrix(x_pos, "X_pos")
        x_unlabeled_matrix = as_numpy_matrix(x_unlabeled, "X_unlabeled")
        ensure_same_feature_count(x_pos_matrix, x_unlabeled_matrix)
        self.x_unlabeled_fit_ = x_unlabeled_matrix
        return x_pos_matrix, x_unlabeled_matrix

    def _require_fit(self) -> None:
        if not self.fitted_:
            raise RuntimeError(f"{self.__class__.__name__} must be fitted before scoring.")

    @abstractmethod
    def fit(self, x_pos: Any, x_unlabeled: Any) -> "BaseRNScreener":
        raise NotImplementedError

    @abstractmethod
    def score_unlabeled(self, x_unlabeled: Any | None = None) -> np.ndarray:
        raise NotImplementedError

    def select_rn(
        self,
        x_unlabeled: Any | None = None,
        ratio: float = 0.05,
        n: int | None = None,
        metadata: pd.DataFrame | None = None,
    ) -> RNSelection:
        scores = self.score_unlabeled(x_unlabeled)
        k = validate_ratio_or_count(len(scores), ratio, n)
        indices = lowest_score_indices(scores, k)
        threshold = float(scores[indices[-1]])
        table = None
        if metadata is not None:
            if len(metadata) != len(scores):
                raise ValueError("metadata must have the same row count as X_unlabeled.")
            score_rows = pd.DataFrame(
                {
                    "u_index": indices,
                    "rn_score": scores[indices].astype(float),
                }
            )
            order = np.argsort(scores, kind="mergesort")
            ranks = np.empty(len(scores), dtype=np.int64)
            ranks[order] = np.arange(1, len(scores) + 1, dtype=np.int64)
            if len(scores) <= 1:
                confidence = np.ones(len(scores), dtype=np.float32)
            else:
                confidence = 1.0 - (ranks - 1).astype(np.float32) / float(len(scores) - 1)
            score_rows["rn_confidence"] = confidence[indices].astype(float)
            score_rows["rn_rank"] = ranks[indices]
            meta_rows = metadata.iloc[indices].reset_index(drop=True).copy()
            table = pd.concat([meta_rows, score_rows.reset_index(drop=True)], axis=1)
        return RNSelection(indices=indices, scores=scores[indices], threshold=threshold, table=table)

    def scores_to_frame(self, x_unlabeled: Any | None = None, metadata: pd.DataFrame | None = None) -> pd.DataFrame:
        return score_frame(self.score_unlabeled(x_unlabeled), metadata)

    def get_params(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in self.__dict__.items()
            if not key.endswith("_") and not key.startswith("_")
        }
