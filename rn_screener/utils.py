"""Shared matrix, metadata, and scoring helpers for RN screeners."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse


def as_numpy_matrix(data: Any, name: str) -> np.ndarray | sparse.spmatrix:
    """Normalize supported matrix inputs to NumPy or CSR matrix form."""
    if isinstance(data, pd.DataFrame):
        matrix = data.to_numpy()
    elif sparse.issparse(data):
        matrix = data
    else:
        matrix = np.asarray(data)

    if matrix.ndim != 2:
        raise ValueError(f"{name} must be a 2D feature matrix.")
    if matrix.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one row.")
    if matrix.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one feature column.")

    if sparse.issparse(matrix):
        matrix = matrix.tocsr()
        if not np.all(np.isfinite(matrix.data)):
            raise ValueError(f"{name} contains NaN or infinite values.")
        return matrix

    matrix = np.asarray(matrix, dtype=np.float32)
    if not np.all(np.isfinite(matrix)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    return matrix


def ensure_same_feature_count(x_pos: Any, x_unlabeled: Any) -> None:
    """Ensure positive and unlabeled matrices share the same feature width."""
    if x_pos.shape[1] != x_unlabeled.shape[1]:
        raise ValueError(
            "X_pos and X_unlabeled must have the same number of feature columns: "
            f"{x_pos.shape[1]} != {x_unlabeled.shape[1]}."
        )


def as_dense_float32(matrix: Any, name: str) -> np.ndarray:
    """Convert a matrix-like object to a dense float32 array."""
    matrix = as_numpy_matrix(matrix, name)
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)


def stack_rows(*matrices: Any) -> np.ndarray | sparse.spmatrix:
    """Stack matrices while preserving sparse storage when needed."""
    if any(sparse.issparse(matrix) for matrix in matrices):
        return sparse.vstack(matrices, format="csr")
    return np.vstack(matrices)


def validate_ratio_or_count(total_rows: int, ratio: float | None, n: int | None) -> int:
    """Resolve either a selection ratio or an explicit RN count."""
    if n is not None:
        if n <= 0:
            raise ValueError("n must be positive.")
        return min(int(n), total_rows)
    if ratio is None:
        raise ValueError("Either ratio or n must be provided.")
    if not 0 < ratio <= 1:
        raise ValueError("ratio must be in the interval (0, 1].")
    return max(1, min(total_rows, int(np.ceil(total_rows * ratio))))


def lowest_score_indices(scores: np.ndarray, k: int) -> np.ndarray:
    if k >= len(scores):
        return np.argsort(scores, kind="mergesort")
    partial = np.argpartition(scores, k - 1)[:k]
    return partial[np.argsort(scores[partial], kind="mergesort")]


def score_frame(scores: np.ndarray, metadata: pd.DataFrame | None = None) -> pd.DataFrame:
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.int64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.int64)
    if len(scores) <= 1:
        confidence = np.ones(len(scores), dtype=np.float32)
    else:
        confidence = 1.0 - (ranks - 1).astype(np.float32) / float(len(scores) - 1)
    frame = pd.DataFrame(
        {
            "u_index": np.arange(len(scores), dtype=np.int64),
            "rn_score": scores.astype(float),
            "rn_confidence": confidence.astype(float),
            "rn_rank": ranks,
        }
    )
    if metadata is not None:
        if len(metadata) != len(scores):
            raise ValueError("metadata must have the same row count as X_unlabeled.")
        return pd.concat([metadata.reset_index(drop=True).copy(), frame], axis=1)
    return frame


def load_feature_matrix(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path, mmap_mode="r")
    if suffix == ".npz":
        try:
            return sparse.load_npz(path)
        except Exception:
            pass
        loaded = np.load(path, mmap_mode="r")
        if "X" in loaded:
            return loaded["X"]
        if len(loaded.files) == 1:
            return loaded[loaded.files[0]]
        raise ValueError(f"{path} has multiple arrays; include one named 'X'.")
    if suffix in {".csv", ".tsv"}:
        sep = "\t" if suffix == ".tsv" else ","
        return pd.read_csv(path, sep=sep).to_numpy(dtype=np.float32)
    raise ValueError(f"Unsupported feature matrix format: {path.suffix}")


def load_metadata(path: Path | None) -> pd.DataFrame | None:
    if path is None:
        return None
    sep = "\t" if path.suffix.lower() == ".tsv" else ","
    return pd.read_csv(path, sep=sep)


def positive_likeness_from_estimator(estimator: Any, x: Any) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        probabilities = estimator.predict_proba(x)
        classes = list(estimator.classes_)
        if 1 not in classes:
            raise ValueError("Estimator classes do not include positive class label 1.")
        return probabilities[:, classes.index(1)].astype(np.float32)
    if hasattr(estimator, "decision_function"):
        return np.asarray(estimator.decision_function(x), dtype=np.float32)
    raise TypeError("Estimator must expose predict_proba or decision_function.")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
