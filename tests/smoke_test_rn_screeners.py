"""Smoke test for the implemented RN screening methods."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rn_screener import (
    BiasedSVMScreener,
    KNNDistanceRNScreener,
    NNPUScreener,
    RocchioSVMScreener,
    SpyScreener,
    UPUScreener,
    WeightedLogisticRegressionScreener,
)


def make_data() -> tuple[np.ndarray, np.ndarray]:
    """Create a tiny synthetic positive and unlabeled feature set."""
    rng = np.random.default_rng(7)
    x_pos = rng.normal(loc=1.0, scale=0.4, size=(30, 6)).astype(np.float32)
    x_unlabeled = np.vstack(
        [
            rng.normal(loc=-1.0, scale=0.5, size=(70, 6)),
            rng.normal(loc=0.8, scale=0.6, size=(30, 6)),
        ]
    ).astype(np.float32)
    return x_pos, x_unlabeled


def main() -> None:
    """Fit each screener on toy data and verify basic outputs."""
    x_pos, x_unlabeled = make_data()
    methods = [
        SpyScreener(spy_ratio=0.2, random_state=1),
        RocchioSVMScreener(initial_rn_ratio=0.2, random_state=1),
        KNNDistanceRNScreener(k=3),
        BiasedSVMScreener(kernel="linear", random_state=1),
        WeightedLogisticRegressionScreener(random_state=1),
        UPUScreener(positive_prior=0.2, epochs=2, batch_size=16, hidden_dim=8, random_state=1, device="cpu"),
        NNPUScreener(positive_prior=0.2, epochs=2, batch_size=16, hidden_dim=8, random_state=1, device="cpu"),
    ]
    for method in methods:
        method.fit(x_pos, x_unlabeled)
        scores = method.score_unlabeled()
        assert scores.shape == (len(x_unlabeled),), method.method_name
        assert np.all(np.isfinite(scores)), method.method_name
        selection = method.select_rn(ratio=0.1)
        assert len(selection.indices) == 10, method.method_name
        print(f"{method.method_name}: ok, threshold={selection.threshold:.6f}")


if __name__ == "__main__":
    main()
