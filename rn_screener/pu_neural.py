"""Neural PU-learning screeners used for reliable-negative selection."""

from __future__ import annotations

from typing import Any

import numpy as np

from rn_screener.base import BaseRNScreener
from rn_screener.utils import as_dense_float32, ensure_same_feature_count

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None


if nn is not None:

    class _MLP(nn.Module):
        """Simple linear or two-layer MLP backbone for PU models."""
        def __init__(self, input_dim: int, hidden_dim: int = 64, model_type: str = "mlp") -> None:
            super().__init__()
            if model_type == "linear":
                self.net = nn.Linear(input_dim, 1)
            elif model_type == "mlp":
                self.net = nn.Sequential(
                    nn.Linear(input_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, 1),
                )
            else:
                raise ValueError("model_type must be 'linear' or 'mlp'.")

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.net(x).squeeze(1)

else:

    class _MLP:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError("torch is required for uPU and nnPU screeners.")


class _TorchPUScreener(BaseRNScreener):
    """Common PyTorch implementation shared by uPU and nnPU screeners."""
    method_name = "torch_pu"

    def __init__(
        self,
        positive_prior: float,
        model_type: str = "mlp",
        hidden_dim: int = 64,
        epochs: int = 20,
        batch_size: int = 256,
        learning_rate: float = 1e-3,
        weight_decay: float = 0.0,
        beta: float = 0.0,
        gamma: float = 1.0,
        device: str = "auto",
        random_state: int | None = 42,
        non_negative: bool = False,
    ) -> None:
        super().__init__(random_state=random_state)
        if not 0 < positive_prior < 1:
            raise ValueError("positive_prior must be in the interval (0, 1).")
        if epochs <= 0:
            raise ValueError("epochs must be positive.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        self.positive_prior = positive_prior
        self.model_type = model_type
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.beta = beta
        self.gamma = gamma
        self.device = device
        self.non_negative = non_negative

    def _resolve_device(self) -> "torch.device":
        if torch is None:
            raise ImportError("torch is required for uPU and nnPU screeners.")
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device(self.device)

    def _seed_torch(self) -> None:
        if self.random_state is not None:
            torch.manual_seed(self.random_state)
            np.random.seed(self.random_state)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.random_state)

    def fit(self, x_pos: Any, x_unlabeled: Any) -> "_TorchPUScreener":
        if torch is None:
            raise ImportError("torch is required for uPU and nnPU screeners.")
        x_pos = as_dense_float32(x_pos, "X_pos")
        x_unlabeled = as_dense_float32(x_unlabeled, "X_unlabeled")
        ensure_same_feature_count(x_pos, x_unlabeled)
        self.x_unlabeled_fit_ = x_unlabeled
        self._seed_torch()
        self.device_ = self._resolve_device()
        self.model_ = _MLP(x_pos.shape[1], hidden_dim=self.hidden_dim, model_type=self.model_type).to(self.device_)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)

        pos_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_pos)),
            batch_size=min(self.batch_size, len(x_pos)),
            shuffle=True,
        )
        unl_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_unlabeled)),
            batch_size=min(self.batch_size, len(x_unlabeled)),
            shuffle=True,
        )
        steps_per_epoch = max(len(pos_loader), len(unl_loader))
        self.training_log_: list[dict[str, float]] = []

        for epoch in range(1, self.epochs + 1):
            metrics = self._train_epoch(pos_loader, unl_loader, optimizer, steps_per_epoch)
            record = {"epoch": float(epoch)}
            for key in ["positive_risk", "negative_risk", "objective", "corrected"]:
                record[key] = float(np.mean([item[key] for item in metrics]))
            self.training_log_.append(record)

        self.fitted_ = True
        self.unlabeled_scores_ = self.score_unlabeled(x_unlabeled)
        self.diagnostics_ = {
            "training_log": self.training_log_,
            "device": str(self.device_),
            "risk_type": "nnPU" if self.non_negative else "uPU",
        }
        return self

    def _train_epoch(
        self,
        pos_loader: "DataLoader",
        unl_loader: "DataLoader",
        optimizer: "torch.optim.Optimizer",
        steps_per_epoch: int,
    ) -> list[dict[str, float]]:
        pos_iter = iter(pos_loader)
        unl_iter = iter(unl_loader)
        epoch_metrics: list[dict[str, float]] = []
        self.model_.train()
        for _ in range(steps_per_epoch):
            try:
                (pos_batch,) = next(pos_iter)
            except StopIteration:
                pos_iter = iter(pos_loader)
                (pos_batch,) = next(pos_iter)
            try:
                (unl_batch,) = next(unl_iter)
            except StopIteration:
                unl_iter = iter(unl_loader)
                (unl_batch,) = next(unl_iter)

            pos_logits = self.model_(pos_batch.to(self.device_))
            unl_logits = self.model_(unl_batch.to(self.device_))
            loss, metrics = self._pu_objective(pos_logits, unl_logits)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_metrics.append(metrics)
        return epoch_metrics

    def _pu_objective(self, pos_logits: "torch.Tensor", unl_logits: "torch.Tensor") -> tuple["torch.Tensor", dict[str, float]]:
        positive_loss = torch.nn.functional.softplus(-pos_logits).mean()
        positive_as_negative_loss = torch.nn.functional.softplus(pos_logits).mean()
        unlabeled_as_negative_loss = torch.nn.functional.softplus(unl_logits).mean()

        positive_risk = self.positive_prior * positive_loss
        negative_risk = unlabeled_as_negative_loss - self.positive_prior * positive_as_negative_loss
        corrected = 0.0
        if self.non_negative and negative_risk < -self.beta:
            objective = positive_risk - self.gamma * negative_risk
            corrected = 1.0
        else:
            objective = positive_risk + negative_risk

        return objective, {
            "positive_risk": float(positive_risk.detach().cpu()),
            "negative_risk": float(negative_risk.detach().cpu()),
            "objective": float(objective.detach().cpu()),
            "corrected": corrected,
        }

    def score_unlabeled(self, x_unlabeled: Any | None = None) -> np.ndarray:
        self._require_fit()
        x_query = self.x_unlabeled_fit_ if x_unlabeled is None else as_dense_float32(x_unlabeled, "X_unlabeled")
        self.model_.eval()
        scores: list[np.ndarray] = []
        loader = DataLoader(
            TensorDataset(torch.from_numpy(np.asarray(x_query, dtype=np.float32))),
            batch_size=self.batch_size,
            shuffle=False,
        )
        with torch.no_grad():
            for (batch,) in loader:
                logits = self.model_(batch.to(self.device_))
                scores.append(torch.sigmoid(logits).cpu().numpy())
        return np.concatenate(scores).astype(np.float32)


class UPUScreener(_TorchPUScreener):
    method_name = "upu"

    def __init__(self, positive_prior: float, **kwargs: Any) -> None:
        super().__init__(positive_prior=positive_prior, non_negative=False, **kwargs)


class NNPUScreener(_TorchPUScreener):
    method_name = "nnpu"

    def __init__(self, positive_prior: float, **kwargs: Any) -> None:
        super().__init__(positive_prior=positive_prior, non_negative=True, **kwargs)
