"""Registry helpers for creating RN screening methods by name."""

from __future__ import annotations

from typing import Any

from rn_screener.base import BaseRNScreener
from rn_screener.classical import (
    BiasedSVMScreener,
    KNNDistanceRNScreener,
    RocchioSVMScreener,
    SpyScreener,
    WeightedLogisticRegressionScreener,
)
from rn_screener.pu_neural import NNPUScreener, UPUScreener


METHOD_REGISTRY: dict[str, type[BaseRNScreener]] = {
    "spy": SpyScreener,
    "rocchio": RocchioSVMScreener,
    "rocchio_svm": RocchioSVMScreener,
    "knn": KNNDistanceRNScreener,
    "distance_knn": KNNDistanceRNScreener,
    "biased_svm": BiasedSVMScreener,
    "weighted_logistic": WeightedLogisticRegressionScreener,
    "upu": UPUScreener,
    "nnpu": NNPUScreener,
}


def create_screener(method: str, **kwargs: Any) -> BaseRNScreener:
    """Instantiate one registered screener from its method key."""
    key = method.lower().replace("-", "_")
    if key not in METHOD_REGISTRY:
        supported = ", ".join(sorted(METHOD_REGISTRY))
        raise ValueError(f"Unsupported method '{method}'. Supported methods: {supported}")
    return METHOD_REGISTRY[key](**kwargs)
