"""Run staged validation to select best training stages for downstream models."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.naive_bayes import ComplementNB
from sklearn.utils.class_weight import compute_class_weight

try:
    from xgboost import XGBClassifier
except ModuleNotFoundError:
    XGBClassifier = None

from rn_screener.validation import (
    NEGATIVE_DIR,
    POSITIVE_INPUT,
    DatasetDefinition,
    discover_negative_datasets,
    load_negative_frame,
    load_positive_frame,
    make_feature_transformer,
    resolve_runtime_n_jobs,
    validate_optional_classifier_dependencies,
)


SUPPORTED_CLASSIFIERS = ["logistic", "complement_nb", "random_forest", "xgboost"]
DEFAULT_CLASSIFIERS = ["logistic", "complement_nb", "random_forest"]
OUTPUT_DIR = Path("staged_validation_outputs")
FEATURE_SETS = ["all", "tcr_only", "no_shortcuts"]


def timestamp() -> str:
    """Return a compact timestamp string for output directory names."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def iso_now() -> str:
    """Return an ISO timestamp with second-level precision."""
    return datetime.now().isoformat(timespec="seconds")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write one JSON payload with consistent formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def sanitize_slug(value: str) -> str:
    chars = []
    for char in value:
        if char.isalnum() or char in {"-", "_"}:
            chars.append(char)
        else:
            chars.append("_")
    return "".join(chars)


class RunLogger:
    """Append timestamped progress messages to the run log and stdout."""
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, message: str) -> None:
        line = f"[{iso_now()}] {message}"
        print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


@dataclass
class StageProgress:
    total_steps: int
    output_path: Path
    logger: RunLogger
    model_name: str
    started_at: str = field(default_factory=iso_now)
    started_monotonic: float = field(default_factory=time.monotonic)
    completed_steps: int = 0
    dataset_name: str = ""
    fold_id: int = 0
    stage_id: int = 0
    phase: str = "starting"

    def snapshot(self, completed: bool = False) -> dict[str, Any]:
        elapsed_seconds = time.monotonic() - self.started_monotonic
        remaining_steps = max(self.total_steps - self.completed_steps, 0)
        eta_seconds = None
        if self.completed_steps:
            eta_seconds = (elapsed_seconds / self.completed_steps) * remaining_steps
        percent = 100.0 if not self.total_steps else (100.0 * self.completed_steps / self.total_steps)
        return {
            "model_name": self.model_name,
            "started_at": self.started_at,
            "updated_at": iso_now(),
            "completed": bool(completed),
            "phase": self.phase,
            "completed_steps": int(self.completed_steps),
            "total_steps": int(self.total_steps),
            "percent_complete": round(percent, 3),
            "elapsed_seconds": round(elapsed_seconds, 3),
            "eta_seconds": None if eta_seconds is None else round(eta_seconds, 3),
            "dataset_name": self.dataset_name,
            "fold_id": int(self.fold_id),
            "stage_id": int(self.stage_id),
        }

    def write(self, completed: bool = False) -> None:
        write_json(self.output_path, self.snapshot(completed))

    def begin(self, dataset_name: str, fold_id: int, stage_id: int, phase: str) -> None:
        self.dataset_name = dataset_name
        self.fold_id = fold_id
        self.stage_id = stage_id
        self.phase = phase
        self.write(completed=False)

    def advance(self, dataset_name: str, fold_id: int, stage_id: int, phase: str) -> None:
        self.dataset_name = dataset_name
        self.fold_id = fold_id
        self.stage_id = stage_id
        self.phase = phase
        self.completed_steps += 1
        self.write(completed=False)

    def finish(self) -> None:
        self.completed_steps = self.total_steps
        self.phase = "completed"
        self.write(completed=True)
        self.logger.log(f"completed model run: {self.model_name}")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for staged validation."""
    parser = argparse.ArgumentParser(
        description=(
            "Run staged nested cross-validation for downstream validation models, "
            "saving per-fold checkpoints, history files, metrics, plots, and progress logs."
        )
    )
    parser.add_argument("--positive-input", type=Path, default=POSITIVE_INPUT)
    parser.add_argument("--negative-dir", type=Path, default=NEGATIVE_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument(
        "--classifiers",
        nargs="+",
        default=list(DEFAULT_CLASSIFIERS),
        choices=SUPPORTED_CLASSIFIERS,
        help=(
            "Validation classifiers to run. Defaults to logistic, complement_nb, "
            "and random_forest; xgboost remains available when requested explicitly."
        ),
    )
    parser.add_argument("--feature-set", default="all", choices=FEATURE_SETS)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--inner-val-fraction", type=float, default=0.2)
    parser.add_argument("--stage-count", type=int, default=10)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--max-rows-per-class", type=int, default=None)
    parser.add_argument("--positive-cdr3b-col", default=None)
    parser.add_argument("--positive-peptide-col", default="Peptide")
    parser.add_argument("--positive-hla-col", default=None)
    parser.add_argument("--negative-cdr3b-col", default="CDR3b")
    parser.add_argument("--negative-peptide-col", default=None)
    parser.add_argument("--negative-hla-col", default=None)
    parser.add_argument("--cdr3b-ngram-min", type=int, default=3)
    parser.add_argument("--cdr3b-ngram-max", type=int, default=5)
    parser.add_argument("--peptide-ngram-min", type=int, default=2)
    parser.add_argument("--peptide-ngram-max", type=int, default=4)
    parser.add_argument("--hla-ngram-min", type=int, default=2)
    parser.add_argument("--hla-ngram-max", type=int, default=4)
    parser.add_argument("--min-df", type=int, default=1)
    parser.add_argument("--logistic-c", type=float, default=0.1)
    parser.add_argument("--logistic-iter-per-stage", type=int, default=50)
    parser.add_argument("--nb-alpha", type=float, default=1.0)
    parser.add_argument("--rf-trees-per-stage", type=int, default=5)
    parser.add_argument("--rf-max-depth", type=int, default=20)
    parser.add_argument("--rf-min-samples-leaf", type=int, default=2)
    parser.add_argument("--rf-max-samples", type=float, default=0.1)
    parser.add_argument("--xgb-rounds-per-stage", type=int, default=30)
    parser.add_argument("--xgb-max-depth", type=int, default=6)
    parser.add_argument("--xgb-learning-rate", type=float, default=0.1)
    parser.add_argument(
        "--xgb-tree-method",
        default="hist",
        choices=["auto", "exact", "approx", "hist"],
        help="Tree construction algorithm for XGBoost staged training.",
    )
    parser.add_argument(
        "--xgb-device",
        default="cpu",
        choices=["cpu", "cuda"],
        help="Execution device for XGBoost. Use 'cuda' on GPU-enabled HPC nodes.",
    )
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--allow-windows-parallel", action="store_true")
    parser.add_argument("--save-plots", action="store_true")
    return parser.parse_args()


def ensure_valid_args(args: argparse.Namespace) -> None:
    if args.stage_count <= 0:
        raise ValueError("stage_count must be positive.")
    if args.n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    if not 0.0 < args.inner_val_fraction < 0.5:
        raise ValueError("inner_val_fraction must be between 0 and 0.5.")
    if args.logistic_iter_per_stage <= 0:
        raise ValueError("logistic_iter_per_stage must be positive.")
    if args.rf_trees_per_stage <= 0:
        raise ValueError("rf_trees_per_stage must be positive.")
    if args.xgb_rounds_per_stage <= 0:
        raise ValueError("xgb_rounds_per_stage must be positive.")
    if args.xgb_device == "cuda" and args.xgb_tree_method == "exact":
        raise ValueError("XGBoost with xgb_device='cuda' does not support xgb_tree_method='exact'. Use 'hist'.")


def classifier_total_steps(args: argparse.Namespace, dataset_count: int) -> int:
    return dataset_count * args.n_splits * (args.stage_count + 1)


def outer_splitter(args: argparse.Namespace) -> StratifiedKFold:
    return StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.random_seed)


def predicted_scores(estimator: Any, x_matrix: Any) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict_proba(x_matrix)[:, 1], dtype=float)
    if hasattr(estimator, "decision_function"):
        decision = np.asarray(estimator.decision_function(x_matrix), dtype=float)
        clipped = np.clip(decision, -50.0, 50.0)
        return 1.0 / (1.0 + np.exp(-clipped))
    return np.asarray(estimator.predict(x_matrix), dtype=float)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    prob = np.clip(np.asarray(y_prob, dtype=float), 1e-8, 1.0 - 1e-8)
    y_pred = (prob >= 0.5).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    roc_auc = float("nan")
    pr_auc = float("nan")
    if len(np.unique(y_true)) == 2:
        roc_auc = float(roc_auc_score(y_true, prob))
        pr_auc = float(average_precision_score(y_true, prob))
    return {
        "loss": float(log_loss(y_true, prob, labels=[0, 1])),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)) if len(np.unique(y_true)) == 2 else float("nan"),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) == 2 else float("nan"),
        "brier_score": float(brier_score_loss(y_true, prob)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def prediction_frame(frame: pd.DataFrame, y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
    prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    return pd.DataFrame(
        {
            "source": frame["source"].to_numpy(),
            "source_id": frame["source_id"].to_numpy(),
            "label": y_true.astype(int),
            "probability": prob,
            "prediction": (prob >= 0.5).astype(int),
            "CDR3b": frame["CDR3b"].to_numpy(),
            "Peptide": frame["Peptide"].to_numpy(),
            "HLA": frame["HLA"].to_numpy(),
        }
    )


def build_feature_transformer(args: argparse.Namespace) -> Any:
    return make_feature_transformer(
        feature_set=args.feature_set,
        cdr3b_ngram=(args.cdr3b_ngram_min, args.cdr3b_ngram_max),
        peptide_ngram=(args.peptide_ngram_min, args.peptide_ngram_max),
        hla_ngram=(args.hla_ngram_min, args.hla_ngram_max),
        min_df=args.min_df,
    )


def initialize_estimator(classifier_name: str, args: argparse.Namespace, seed: int) -> Any:
    if classifier_name == "logistic":
        return LogisticRegression(
            C=args.logistic_c,
            class_weight="balanced",
            solver="saga",
            max_iter=args.logistic_iter_per_stage,
            warm_start=True,
            random_state=seed,
        )
    if classifier_name == "complement_nb":
        return ComplementNB(alpha=max(args.nb_alpha, 1e-9))
    if classifier_name == "random_forest":
        return RandomForestClassifier(
            class_weight=None,
            n_estimators=args.rf_trees_per_stage,
            max_depth=args.rf_max_depth,
            min_samples_leaf=args.rf_min_samples_leaf,
            max_samples=args.rf_max_samples,
            n_jobs=args.n_jobs,
            random_state=seed,
            warm_start=True,
        )
    if classifier_name == "xgboost":
        if XGBClassifier is None:
            raise RuntimeError("Classifier 'xgboost' requires xgboost in the active Python environment.")
        return XGBClassifier(
            n_estimators=args.xgb_rounds_per_stage,
            max_depth=args.xgb_max_depth,
            learning_rate=args.xgb_learning_rate,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method=args.xgb_tree_method,
            device=args.xgb_device,
            random_state=seed,
            n_jobs=args.n_jobs,
            verbosity=0,
        )
    raise ValueError(f"Unsupported classifier: {classifier_name}")


def balanced_class_weight_dict(y_train: np.ndarray) -> dict[int, float]:
    classes = np.array([0, 1], dtype=np.int8)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train.astype(np.int8))
    return {int(label): float(weight) for label, weight in zip(classes, weights)}


def train_one_stage(
    classifier_name: str,
    estimator: Any | None,
    x_train: Any,
    y_train: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> Any:
    if classifier_name == "logistic":
        model = estimator if estimator is not None else initialize_estimator(classifier_name, args, seed)
        model.fit(x_train, y_train)
        return model
    if classifier_name == "complement_nb":
        model = estimator if estimator is not None else initialize_estimator(classifier_name, args, seed)
        if estimator is None:
            model.partial_fit(x_train, y_train, classes=np.array([0, 1], dtype=np.int8))
        else:
            model.partial_fit(x_train, y_train)
        return model
    if classifier_name == "random_forest":
        model = estimator if estimator is not None else initialize_estimator(classifier_name, args, seed)
        model.set_params(class_weight=balanced_class_weight_dict(y_train))
        if estimator is not None:
            model.set_params(n_estimators=model.n_estimators + args.rf_trees_per_stage)
        model.fit(x_train, y_train)
        return model
    if classifier_name == "xgboost":
        if estimator is None:
            model = initialize_estimator(classifier_name, args, seed)
            model.fit(x_train, y_train, verbose=False)
            return model
        model = initialize_estimator(classifier_name, args, seed)
        model.fit(x_train, y_train, xgb_model=estimator.get_booster(), verbose=False)
        return model
    raise ValueError(f"Unsupported classifier: {classifier_name}")


def stage_size_for_model(classifier_name: str, stage_id: int, args: argparse.Namespace) -> int:
    if classifier_name == "logistic":
        return stage_id * args.logistic_iter_per_stage
    if classifier_name == "complement_nb":
        return stage_id
    if classifier_name == "random_forest":
        return stage_id * args.rf_trees_per_stage
    if classifier_name == "xgboost":
        return stage_id * args.xgb_rounds_per_stage
    raise ValueError(f"Unsupported classifier: {classifier_name}")


def fit_model_to_stage(
    classifier_name: str,
    x_train: Any,
    y_train: np.ndarray,
    args: argparse.Namespace,
    seed: int,
    target_stage: int,
) -> Any:
    estimator = None
    for _ in range(target_stage):
        estimator = train_one_stage(classifier_name, estimator, x_train, y_train, args, seed)
    if estimator is None:
        raise RuntimeError(f"Could not train classifier {classifier_name} to stage {target_stage}.")
    return estimator


def baseline_probabilities(y_true: np.ndarray) -> np.ndarray:
    """Return the stage-0 untrained baseline probabilities."""
    return np.full(len(y_true), 0.5, dtype=float)


def build_split_frame(
    data: pd.DataFrame,
    outer_train_index: np.ndarray,
    outer_test_index: np.ndarray,
    inner_train_index: np.ndarray,
    inner_val_index: np.ndarray,
) -> pd.DataFrame:
    split_df = data[["source", "source_id", "label", "CDR3b", "Peptide", "HLA"]].copy()
    split_df["outer_role"] = "unused"
    split_df.loc[outer_train_index, "outer_role"] = "train"
    split_df.loc[outer_test_index, "outer_role"] = "test"
    split_df["inner_role"] = ""
    split_df.loc[inner_train_index, "inner_role"] = "train"
    split_df.loc[inner_val_index, "inner_role"] = "val"
    split_df["row_index"] = split_df.index.astype(int)
    return split_df


def summarize_split(split_df: pd.DataFrame) -> dict[str, Any]:
    summary: dict[str, Any] = {"rows": int(len(split_df))}
    outer = split_df.groupby(["outer_role", "label"]).size()
    inner = split_df.loc[split_df["outer_role"] == "train"].groupby(["inner_role", "label"]).size()
    summary["outer_counts"] = {f"{role}_label_{label}": int(count) for (role, label), count in outer.items()}
    summary["inner_counts"] = {f"{role}_label_{label}": int(count) for (role, label), count in inner.items()}
    return summary


def select_best_stage(history_rows: list[dict[str, Any]]) -> dict[str, Any]:
    selectable = [row for row in history_rows if int(row["stage"]) > 0]
    if not selectable:
        raise RuntimeError("No trained stages are available for best-stage selection.")
    ordered = sorted(selectable, key=lambda row: (float(row["val_mcc"]), -float(row["stage"])), reverse=True)
    best_row = ordered[0]
    return {
        "selected_stage": int(best_row["stage"]),
        "selection_metric": "val_mcc",
        "selection_rule": "highest val_mcc, tie-breaker prefers earlier stage",
        "best_val_mcc": float(best_row["val_mcc"]),
        "best_val_loss": float(best_row["val_loss"]),
    }


def aggregate_stage_history(stage_history: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    group_columns = ["dataset_name", "stage"]
    metric_columns = ["train_loss", "val_loss", "train_mcc", "val_mcc", "train_pr_auc", "val_pr_auc", "train_roc_auc", "val_roc_auc"]
    rows: list[dict[str, Any]] = []
    for key, group in stage_history.groupby(group_columns, dropna=False):
        dataset_name, stage = key
        row = {"dataset_name": dataset_name, "stage": int(stage), "fold_count": int(group["fold_id"].nunique())}
        for metric in metric_columns:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=0))
            row[f"{metric}_min"] = float(group[metric].min())
            row[f"{metric}_max"] = float(group[metric].max())
        rows.append(row)
    by_dataset = pd.DataFrame(rows).sort_values(["dataset_name", "stage"]).reset_index(drop=True)

    overall_rows: list[dict[str, Any]] = []
    for stage, group in stage_history.groupby("stage", dropna=False):
        row = {"stage": int(stage), "dataset_count": int(group["dataset_name"].nunique()), "fold_rows": int(len(group))}
        for metric in metric_columns:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=0))
        overall_rows.append(row)
    overall = pd.DataFrame(overall_rows).sort_values("stage").reset_index(drop=True)
    return by_dataset, overall


def plot_curves(
    aggregate_dir: Path,
    stage_history: pd.DataFrame,
    classifier_name: str,
    max_stage: int | None = None,
    stage_axis_max: int | None = None,
    loss_axis_range: tuple[float, float] | None = None,
    mcc_axis_range: tuple[float, float] | None = None,
    add_stage_zero_anchor: bool = False,
    smooth_curves: bool = False,
    smooth_points: int = 300,
) -> list[Path]:
    from rn_screener.validation import load_matplotlib_pyplot
    from scipy.interpolate import PchipInterpolator

    plt = load_matplotlib_pyplot()
    plot_dir = aggregate_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    output_paths: list[Path] = []
    if max_stage is not None and max_stage <= 0:
        raise ValueError("max_stage must be positive when provided.")
    if stage_axis_max is not None and stage_axis_max <= 0:
        raise ValueError("stage_axis_max must be positive when provided.")
    if loss_axis_range is not None and loss_axis_range[0] >= loss_axis_range[1]:
        raise ValueError("loss_axis_range must be an increasing (min, max) tuple.")
    if mcc_axis_range is not None and mcc_axis_range[0] >= mcc_axis_range[1]:
        raise ValueError("mcc_axis_range must be an increasing (min, max) tuple.")
    if smooth_points <= 1:
        raise ValueError("smooth_points must be greater than 1.")

    def with_stage_zero_anchor(frame: pd.DataFrame) -> pd.DataFrame:
        if frame.empty or not add_stage_zero_anchor:
            return frame
        if int(frame["stage"].min()) == 0:
            return frame
        anchor = frame.iloc[[0]].copy()
        anchor.loc[:, "stage"] = 0
        return pd.concat([anchor, frame], ignore_index=True)

    def smooth_xy(x_values: np.ndarray, y_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if (not smooth_curves) or len(x_values) < 2:
            return x_values, y_values
        if len(np.unique(x_values)) < 2:
            return x_values, y_values
        x_dense = np.linspace(float(x_values.min()), float(x_values.max()), smooth_points)
        interpolator = PchipInterpolator(x_values, y_values)
        return x_dense, interpolator(x_dense)

    def draw_band(ax: Any, x_values: np.ndarray, lower: np.ndarray, upper: np.ndarray, color: str) -> None:
        ax.fill_between(
            x_values,
            lower,
            upper,
            color=color,
            alpha=0.28,
            zorder=1,
        )
        ax.plot(x_values, lower, color=color, alpha=0.35, linewidth=0.9, zorder=2)
        ax.plot(x_values, upper, color=color, alpha=0.35, linewidth=0.9, zorder=2)

    datasets = sorted(stage_history["dataset_name"].astype(str).unique())
    for dataset_name in datasets:
        subset = stage_history[stage_history["dataset_name"].astype(str) == dataset_name].copy()
        if max_stage is not None:
            subset = subset.loc[subset["stage"].astype(int) <= max_stage].copy()
        stage_values = sorted(subset["stage"].astype(int).unique())
        if not stage_values:
            continue
        mean_frame = subset.groupby("stage", dropna=False).agg(
            train_loss_mean=("train_loss", "mean"),
            train_loss_std=("train_loss", lambda values: float(np.std(values, ddof=0))),
            val_loss_mean=("val_loss", "mean"),
            val_loss_std=("val_loss", lambda values: float(np.std(values, ddof=0))),
            train_mcc_mean=("train_mcc", "mean"),
            train_mcc_std=("train_mcc", lambda values: float(np.std(values, ddof=0))),
            val_mcc_mean=("val_mcc", "mean"),
            val_mcc_std=("val_mcc", lambda values: float(np.std(values, ddof=0))),
        ).reset_index()
        mean_frame = mean_frame.sort_values("stage").reset_index(drop=True)
        mean_frame = with_stage_zero_anchor(mean_frame)

        slug = sanitize_slug(dataset_name)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        x_axis = mean_frame["stage"].to_numpy(dtype=float)

        train_loss_mean = mean_frame["train_loss_mean"].to_numpy(dtype=float)
        train_loss_std = mean_frame["train_loss_std"].to_numpy(dtype=float)
        val_loss_mean = mean_frame["val_loss_mean"].to_numpy(dtype=float)
        val_loss_std = mean_frame["val_loss_std"].to_numpy(dtype=float)
        train_mcc_mean = mean_frame["train_mcc_mean"].to_numpy(dtype=float)
        train_mcc_std = mean_frame["train_mcc_std"].to_numpy(dtype=float)
        val_mcc_mean = mean_frame["val_mcc_mean"].to_numpy(dtype=float)
        val_mcc_std = mean_frame["val_mcc_std"].to_numpy(dtype=float)

        train_loss_x, train_loss_y = smooth_xy(x_axis, train_loss_mean)
        _, train_loss_upper = smooth_xy(x_axis, train_loss_mean + train_loss_std)
        _, train_loss_lower = smooth_xy(x_axis, train_loss_mean - train_loss_std)
        val_loss_x, val_loss_y = smooth_xy(x_axis, val_loss_mean)
        _, val_loss_upper = smooth_xy(x_axis, val_loss_mean + val_loss_std)
        _, val_loss_lower = smooth_xy(x_axis, val_loss_mean - val_loss_std)
        train_mcc_x, train_mcc_y = smooth_xy(x_axis, train_mcc_mean)
        _, train_mcc_upper = smooth_xy(x_axis, train_mcc_mean + train_mcc_std)
        _, train_mcc_lower = smooth_xy(x_axis, train_mcc_mean - train_mcc_std)
        val_mcc_x, val_mcc_y = smooth_xy(x_axis, val_mcc_mean)
        _, val_mcc_upper = smooth_xy(x_axis, val_mcc_mean + val_mcc_std)
        _, val_mcc_lower = smooth_xy(x_axis, val_mcc_mean - val_mcc_std)

        axes[0].plot(train_loss_x, train_loss_y, color="#1f77b4", linewidth=2, label="train loss")
        draw_band(axes[0], train_loss_x, train_loss_lower, train_loss_upper, "#1f77b4")
        axes[0].plot(val_loss_x, val_loss_y, color="#d62728", linewidth=2, label="val loss")
        draw_band(axes[0], val_loss_x, val_loss_lower, val_loss_upper, "#d62728")
        axes[0].scatter(x_axis, train_loss_mean, color="#1f77b4", s=18, zorder=3)
        axes[0].scatter(x_axis, val_loss_mean, color="#d62728", s=18, zorder=3)
        axes[0].set_title(f"{dataset_name} loss")
        axes[0].set_xlabel("Stage")
        axes[0].set_ylabel("Log loss")
        if stage_axis_max is not None:
            axes[0].set_xlim(0.0, float(stage_axis_max))
            axes[0].set_xticks(np.arange(0, stage_axis_max + 1, 2))
        if loss_axis_range is not None:
            axes[0].set_ylim(float(loss_axis_range[0]), float(loss_axis_range[1]))
        axes[0].grid(alpha=0.25)
        axes[0].legend()

        axes[1].plot(train_mcc_x, train_mcc_y, color="#1f77b4", linewidth=2, label="train MCC")
        draw_band(axes[1], train_mcc_x, train_mcc_lower, train_mcc_upper, "#1f77b4")
        axes[1].plot(val_mcc_x, val_mcc_y, color="#2ca02c", linewidth=2, label="val MCC")
        draw_band(axes[1], val_mcc_x, val_mcc_lower, val_mcc_upper, "#2ca02c")
        axes[1].scatter(x_axis, train_mcc_mean, color="#1f77b4", s=18, zorder=3)
        axes[1].scatter(x_axis, val_mcc_mean, color="#2ca02c", s=18, zorder=3)
        axes[1].set_title(f"{dataset_name} MCC")
        axes[1].set_xlabel("Stage")
        axes[1].set_ylabel("MCC")
        if stage_axis_max is not None:
            axes[1].set_xlim(0.0, float(stage_axis_max))
            axes[1].set_xticks(np.arange(0, stage_axis_max + 1, 2))
        if mcc_axis_range is not None:
            axes[1].set_ylim(float(mcc_axis_range[0]), float(mcc_axis_range[1]))
        axes[1].grid(alpha=0.25)
        axes[1].legend()

        fig.suptitle(f"{classifier_name} staged training curves", fontsize=12, fontweight="bold")
        fig.tight_layout()
        output_path = plot_dir / f"{slug}_training_curves.png"
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        output_paths.append(output_path)
    return output_paths


def save_stage_checkpoint(path: Path, estimator: Any, classifier_name: str, stage_id: int, seed: int, stage_size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "classifier": classifier_name,
            "stage": int(stage_id),
            "stage_size": int(stage_size),
            "seed": int(seed),
            "estimator": estimator,
        },
        path,
        compress=3,
    )


def run_single_fold(
    classifier_name: str,
    definition: DatasetDefinition,
    data: pd.DataFrame,
    x_all: pd.DataFrame,
    y_all: np.ndarray,
    outer_train_index: np.ndarray,
    outer_test_index: np.ndarray,
    args: argparse.Namespace,
    model_dir: Path,
    logger: RunLogger,
    progress: StageProgress,
    dataset_index: int,
    fold_id: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fold_dir = model_dir / "datasets" / definition.name / f"fold_{fold_id}"
    split_dir = fold_dir / "split"
    checkpoints_dir = fold_dir / "checkpoints"
    logs_dir = fold_dir / "logs"
    eval_dir = fold_dir / "eval"
    metadata_dir = fold_dir / "metadata"
    for directory in [split_dir, checkpoints_dir, logs_dir, eval_dir, metadata_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    inner_seed = int(args.random_seed + dataset_index * 1000 + fold_id)
    x_outer_train = x_all.iloc[outer_train_index]
    y_outer_train = y_all[outer_train_index]
    x_outer_test = x_all.iloc[outer_test_index]
    y_outer_test = y_all[outer_test_index]
    outer_train_data = data.iloc[outer_train_index].reset_index(drop=True)
    outer_test_data = data.iloc[outer_test_index].reset_index(drop=True)

    class_counts = np.bincount(y_outer_train.astype(int), minlength=2)
    if class_counts.min() < 2:
        raise ValueError(
            f"{definition.name} fold={fold_id} does not have enough class rows for inner validation split: {class_counts.tolist()}"
        )

    inner_splitter = StratifiedShuffleSplit(n_splits=1, test_size=args.inner_val_fraction, random_state=inner_seed)
    inner_train_rel, inner_val_rel = next(inner_splitter.split(x_outer_train, y_outer_train))
    inner_train_index = outer_train_index[inner_train_rel]
    inner_val_index = outer_train_index[inner_val_rel]
    split_df = build_split_frame(data, outer_train_index, outer_test_index, inner_train_index, inner_val_index)
    split_df.to_csv(split_dir / "split_ids.csv", index=False, encoding="utf-8-sig")
    write_json(split_dir / "split_summary.json", summarize_split(split_df))

    x_inner_train = outer_train_data.iloc[inner_train_rel].reset_index(drop=True)
    y_inner_train = y_outer_train[inner_train_rel]
    x_inner_val = outer_train_data.iloc[inner_val_rel].reset_index(drop=True)
    y_inner_val = y_outer_train[inner_val_rel]

    inner_transformer = build_feature_transformer(args)
    x_inner_train_matrix = inner_transformer.fit_transform(x_inner_train)
    x_inner_val_matrix = inner_transformer.transform(x_inner_val)
    joblib.dump(inner_transformer, checkpoints_dir / "inner_feature_transformer.joblib", compress=3)

    history_rows: list[dict[str, Any]] = []
    estimator = None
    best_stage = 0
    best_val_mcc = -float("inf")
    best_val_predictions: pd.DataFrame | None = None
    best_val_metrics: dict[str, Any] | None = None

    stage0_train_prob = baseline_probabilities(y_inner_train)
    stage0_val_prob = baseline_probabilities(y_inner_val)
    stage0_train_metrics = compute_metrics(y_inner_train, stage0_train_prob)
    stage0_val_metrics = compute_metrics(y_inner_val, stage0_val_prob)
    stage0_row = {
        "dataset_name": definition.name,
        "pu_method": definition.source_method,
        "sampling_strategy": definition.strategy,
        "classifier": classifier_name,
        "feature_set": args.feature_set,
        "fold_id": int(fold_id),
        "stage": 0,
        "stage_size": 0,
        "seed": int(inner_seed),
        "train_rows": int(len(y_inner_train)),
        "val_rows": int(len(y_inner_val)),
        "epoch_time_sec": 0.0,
        "train_loss": float(stage0_train_metrics["loss"]),
        "val_loss": float(stage0_val_metrics["loss"]),
        "train_mcc": float(stage0_train_metrics["mcc"]),
        "val_mcc": float(stage0_val_metrics["mcc"]),
        "train_pr_auc": float(stage0_train_metrics["pr_auc"]),
        "val_pr_auc": float(stage0_val_metrics["pr_auc"]),
        "train_roc_auc": float(stage0_train_metrics["roc_auc"]),
        "val_roc_auc": float(stage0_val_metrics["roc_auc"]),
        "train_bal_acc": float(stage0_train_metrics["bal_acc"]),
        "val_bal_acc": float(stage0_val_metrics["bal_acc"]),
        "train_precision": float(stage0_train_metrics["precision"]),
        "val_precision": float(stage0_val_metrics["precision"]),
        "train_recall": float(stage0_train_metrics["recall"]),
        "val_recall": float(stage0_val_metrics["recall"]),
        "is_best": 0,
    }
    history_rows.append(stage0_row)
    pd.DataFrame(history_rows).to_csv(logs_dir / "history.csv", index=False, encoding="utf-8-sig")

    for stage_id in range(1, args.stage_count + 1):
        progress.begin(definition.name, fold_id, stage_id, "inner_train")
        stage_start = time.monotonic()
        estimator = train_one_stage(classifier_name, estimator, x_inner_train_matrix, y_inner_train, args, inner_seed)
        train_prob = predicted_scores(estimator, x_inner_train_matrix)
        val_prob = predicted_scores(estimator, x_inner_val_matrix)
        train_metrics = compute_metrics(y_inner_train, train_prob)
        val_metrics = compute_metrics(y_inner_val, val_prob)
        elapsed = time.monotonic() - stage_start
        stage_size = stage_size_for_model(classifier_name, stage_id, args)
        stage_row = {
            "dataset_name": definition.name,
            "pu_method": definition.source_method,
            "sampling_strategy": definition.strategy,
            "classifier": classifier_name,
            "feature_set": args.feature_set,
            "fold_id": int(fold_id),
            "stage": int(stage_id),
            "stage_size": int(stage_size),
            "seed": int(inner_seed),
            "train_rows": int(len(y_inner_train)),
            "val_rows": int(len(y_inner_val)),
            "epoch_time_sec": float(elapsed),
            "train_loss": float(train_metrics["loss"]),
            "val_loss": float(val_metrics["loss"]),
            "train_mcc": float(train_metrics["mcc"]),
            "val_mcc": float(val_metrics["mcc"]),
            "train_pr_auc": float(train_metrics["pr_auc"]),
            "val_pr_auc": float(val_metrics["pr_auc"]),
            "train_roc_auc": float(train_metrics["roc_auc"]),
            "val_roc_auc": float(val_metrics["roc_auc"]),
            "train_bal_acc": float(train_metrics["bal_acc"]),
            "val_bal_acc": float(val_metrics["bal_acc"]),
            "train_precision": float(train_metrics["precision"]),
            "val_precision": float(val_metrics["precision"]),
            "train_recall": float(train_metrics["recall"]),
            "val_recall": float(val_metrics["recall"]),
            "is_best": 0,
        }
        if (val_metrics["mcc"] > best_val_mcc) or (
            math.isclose(float(val_metrics["mcc"]), float(best_val_mcc), rel_tol=0.0, abs_tol=1e-12) and stage_id < best_stage
        ):
            for previous in history_rows:
                previous["is_best"] = 0
            best_stage = stage_id
            best_val_mcc = float(val_metrics["mcc"])
            stage_row["is_best"] = 1
            best_val_predictions = prediction_frame(x_inner_val, y_inner_val, val_prob)
            best_val_metrics = {
                **val_metrics,
                "stage": int(stage_id),
                "stage_size": int(stage_size),
                "fold_id": int(fold_id),
            }
            save_stage_checkpoint(checkpoints_dir / "best_inner_stage.joblib", estimator, classifier_name, stage_id, inner_seed, stage_size)
        history_rows.append(stage_row)
        pd.DataFrame(history_rows).to_csv(logs_dir / "history.csv", index=False, encoding="utf-8-sig")
        save_stage_checkpoint(
            checkpoints_dir / f"stage_{stage_id:02d}.joblib",
            estimator,
            classifier_name,
            stage_id,
            inner_seed,
            stage_size,
        )
        progress.advance(definition.name, fold_id, stage_id, "inner_train")
        logger.log(
            f"classifier={classifier_name} dataset={definition.name} fold={fold_id} "
            f"stage={stage_id}/{args.stage_count} train_mcc={train_metrics['mcc']:.4f} val_mcc={val_metrics['mcc']:.4f}"
        )

    if best_stage <= 0 or best_val_predictions is None or best_val_metrics is None:
        raise RuntimeError(f"{definition.name} fold={fold_id} did not produce a best validation stage.")

    selection = select_best_stage(history_rows)
    write_json(
        metadata_dir / "best_stage.json",
        {
            **selection,
            "classifier": classifier_name,
            "dataset_name": definition.name,
            "feature_set": args.feature_set,
            "fold_id": int(fold_id),
            "checkpoint": str(checkpoints_dir / "best_inner_stage.joblib"),
        },
    )
    write_json(metadata_dir / "fold_config.json", vars(args))
    best_val_predictions.to_csv(eval_dir / "best_val_predictions.csv", index=False, encoding="utf-8-sig")
    write_json(eval_dir / "best_stage_val_metrics.json", best_val_metrics)

    progress.begin(definition.name, fold_id, best_stage, "outer_refit")
    outer_transformer = build_feature_transformer(args)
    x_outer_train_matrix = outer_transformer.fit_transform(x_outer_train.reset_index(drop=True))
    x_outer_test_matrix = outer_transformer.transform(x_outer_test.reset_index(drop=True))
    joblib.dump(outer_transformer, checkpoints_dir / "outer_feature_transformer.joblib", compress=3)

    final_estimator = fit_model_to_stage(classifier_name, x_outer_train_matrix, y_outer_train, args, inner_seed, best_stage)
    final_stage_size = stage_size_for_model(classifier_name, best_stage, args)
    save_stage_checkpoint(
        checkpoints_dir / "final_outer_train_best_stage.joblib",
        final_estimator,
        classifier_name,
        best_stage,
        inner_seed,
        final_stage_size,
    )
    test_prob = predicted_scores(final_estimator, x_outer_test_matrix)
    test_metrics = compute_metrics(y_outer_test, test_prob)
    final_train_prob = predicted_scores(final_estimator, x_outer_train_matrix)
    final_train_metrics = compute_metrics(y_outer_train, final_train_prob)
    write_json(
        eval_dir / "test_metrics.json",
        {
            **test_metrics,
            "best_stage": int(best_stage),
            "stage_size": int(final_stage_size),
            "fold_id": int(fold_id),
            "n_test": int(len(y_outer_test)),
            "n_test_pos": int(np.sum(y_outer_test == 1)),
            "n_test_neg": int(np.sum(y_outer_test == 0)),
        },
    )
    write_json(
        eval_dir / "final_outer_train_metrics.json",
        {
            **final_train_metrics,
            "best_stage": int(best_stage),
            "stage_size": int(final_stage_size),
            "fold_id": int(fold_id),
            "n_train": int(len(y_outer_train)),
        },
    )
    prediction_frame(outer_test_data, y_outer_test, test_prob).to_csv(
        eval_dir / "test_predictions.csv", index=False, encoding="utf-8-sig"
    )
    progress.advance(definition.name, fold_id, best_stage, "outer_refit")
    write_json(
        metadata_dir / "run_status.json",
        {
            "completed": True,
            "updated_at": iso_now(),
            "classifier": classifier_name,
            "dataset_name": definition.name,
            "fold_id": int(fold_id),
            "best_stage": int(best_stage),
        },
    )
    logger.log(
        f"classifier={classifier_name} dataset={definition.name} fold={fold_id} "
        f"selected_stage={best_stage} test_mcc={test_metrics['mcc']:.4f}"
    )

    fold_summary = {
        "dataset_name": definition.name,
        "pu_method": definition.source_method,
        "sampling_strategy": definition.strategy,
        "classifier": classifier_name,
        "feature_set": args.feature_set,
        "fold_id": int(fold_id),
        "seed": int(inner_seed),
        "best_stage": int(best_stage),
        "best_stage_size": int(final_stage_size),
        "best_val_mcc": float(selection["best_val_mcc"]),
        "test_loss": float(test_metrics["loss"]),
        "test_mcc": float(test_metrics["mcc"]),
        "test_pr_auc": float(test_metrics["pr_auc"]),
        "test_roc_auc": float(test_metrics["roc_auc"]),
        "test_bal_acc": float(test_metrics["bal_acc"]),
        "test_precision": float(test_metrics["precision"]),
        "test_recall": float(test_metrics["recall"]),
        "test_specificity": float(test_metrics["specificity"]),
        "test_f1": float(test_metrics["f1"]),
        "test_brier_score": float(test_metrics["brier_score"]),
        "n_outer_train": int(len(y_outer_train)),
        "n_outer_test": int(len(y_outer_test)),
    }
    return history_rows, fold_summary


def summarize_fold_results(fold_summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_columns = ["dataset_name", "pu_method", "sampling_strategy", "classifier", "feature_set"]
    metric_columns = [
        "best_stage",
        "best_stage_size",
        "best_val_mcc",
        "test_loss",
        "test_mcc",
        "test_pr_auc",
        "test_roc_auc",
        "test_bal_acc",
        "test_precision",
        "test_recall",
        "test_specificity",
        "test_f1",
        "test_brier_score",
    ]
    for key, group in fold_summary.groupby(group_columns, dropna=False):
        row = dict(zip(group_columns, key))
        row["fold_count"] = int(group["fold_id"].nunique())
        for metric in metric_columns:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=0))
            row[f"{metric}_min"] = float(group[metric].min())
            row[f"{metric}_max"] = float(group[metric].max())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["dataset_name"]).reset_index(drop=True)


def run_model_experiment(
    classifier_name: str,
    positive_frame: pd.DataFrame,
    datasets: list[DatasetDefinition],
    args: argparse.Namespace,
    output_root: Path,
) -> dict[str, Any]:
    model_dir = output_root / classifier_name
    model_dir.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(model_dir / "training_progress.log")
    progress = StageProgress(
        total_steps=classifier_total_steps(args, len(datasets)),
        output_path=model_dir / "progress.json",
        logger=logger,
        model_name=classifier_name,
    )
    progress.write(completed=False)
    logger.log(f"starting model run: {classifier_name}")

    all_history_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    for dataset_index, definition in enumerate(datasets, start=1):
        negative_frame, _ = load_negative_frame(
            definition=definition,
            cdr3b_column=args.negative_cdr3b_col,
            peptide_column=args.negative_peptide_col,
            hla_column=args.negative_hla_col,
            max_rows=args.max_rows_per_class,
            random_seed=args.random_seed,
        )
        data = pd.concat([positive_frame, negative_frame], ignore_index=True)
        x_all = data[["CDR3b", "Peptide", "HLA"]]
        y_all = data["label"].to_numpy(dtype=np.int8)
        outer = outer_splitter(args)
        for fold_id, (outer_train_index, outer_test_index) in enumerate(outer.split(x_all, y_all), start=1):
            history_rows, fold_row = run_single_fold(
                classifier_name=classifier_name,
                definition=definition,
                data=data,
                x_all=x_all,
                y_all=y_all,
                outer_train_index=outer_train_index,
                outer_test_index=outer_test_index,
                args=args,
                model_dir=model_dir,
                logger=logger,
                progress=progress,
                dataset_index=dataset_index,
                fold_id=fold_id,
            )
            all_history_rows.extend(history_rows)
            fold_rows.append(fold_row)

    stage_history = pd.DataFrame(all_history_rows)
    fold_summary = pd.DataFrame(fold_rows)
    aggregate_dir = model_dir / "aggregate"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    stage_history_path = aggregate_dir / "stage_history.csv"
    fold_summary_path = aggregate_dir / "fold_summary.csv"
    stage_history.to_csv(stage_history_path, index=False, encoding="utf-8-sig")
    fold_summary.to_csv(fold_summary_path, index=False, encoding="utf-8-sig")

    dataset_stage_summary, overall_stage_summary = aggregate_stage_history(stage_history)
    dataset_stage_summary_path = aggregate_dir / "stage_summary_by_dataset.csv"
    overall_stage_summary_path = aggregate_dir / "stage_summary_overall.csv"
    dataset_stage_summary.to_csv(dataset_stage_summary_path, index=False, encoding="utf-8-sig")
    overall_stage_summary.to_csv(overall_stage_summary_path, index=False, encoding="utf-8-sig")

    final_test_summary = summarize_fold_results(fold_summary)
    final_test_summary_path = aggregate_dir / "final_test_summary.csv"
    final_test_summary.to_csv(final_test_summary_path, index=False, encoding="utf-8-sig")

    plot_paths: list[Path] = []
    if args.save_plots:
        plot_paths = plot_curves(aggregate_dir, stage_history, classifier_name)

    manifest = {
        "classifier": classifier_name,
        "model_dir": str(model_dir),
        "training_log": str(model_dir / "training_progress.log"),
        "progress_file": str(model_dir / "progress.json"),
        "stage_history": str(stage_history_path),
        "fold_summary": str(fold_summary_path),
        "stage_summary_by_dataset": str(dataset_stage_summary_path),
        "stage_summary_overall": str(overall_stage_summary_path),
        "final_test_summary": str(final_test_summary_path),
        "plots": [str(path) for path in plot_paths],
        "dataset_count": int(len(datasets)),
        "fold_count": int(args.n_splits),
        "stage_count": int(args.stage_count),
    }
    write_json(model_dir / "manifest.json", manifest)
    progress.finish()
    return manifest


def resolve_output_root(output_dir: Path | None) -> Path:
    if output_dir is not None:
        return output_dir
    return OUTPUT_DIR / f"staged_validation_run_{timestamp()}"


def run_staged_validation_experiment(
    positive_input: Path,
    negative_dir: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    ensure_valid_args(args)
    validate_optional_classifier_dependencies(args.classifiers)
    effective_n_jobs = resolve_runtime_n_jobs(int(args.n_jobs), bool(getattr(args, "allow_windows_parallel", False)))
    runtime_args = argparse.Namespace(**vars(args))
    runtime_args.n_jobs = effective_n_jobs
    output_dir.mkdir(parents=True, exist_ok=True)

    positive_frame, positive_columns = load_positive_frame(
        path=positive_input,
        cdr3b_column=args.positive_cdr3b_col,
        peptide_column=args.positive_peptide_col,
        hla_column=args.positive_hla_col,
        max_rows=args.max_rows_per_class,
        random_seed=args.random_seed,
    )
    datasets = discover_negative_datasets(negative_dir, args.datasets)
    manifest = {
        "positive_input": str(positive_input),
        "negative_dir": str(negative_dir),
        "output_dir": str(output_dir),
        "classifiers": list(args.classifiers),
        "feature_set": str(args.feature_set),
        "n_splits": int(args.n_splits),
        "inner_val_fraction": float(args.inner_val_fraction),
        "stage_count": int(args.stage_count),
        "random_seed": int(args.random_seed),
        "effective_n_jobs": int(effective_n_jobs),
        "positive_columns": {
            "cdr3b": positive_columns.cdr3b,
            "peptide": positive_columns.peptide,
            "hla": positive_columns.hla,
        },
        "datasets": [definition.name for definition in datasets],
        "model_outputs": {},
    }
    for classifier_name in args.classifiers:
        model_manifest = run_model_experiment(
            classifier_name=classifier_name,
            positive_frame=positive_frame,
            datasets=datasets,
            args=runtime_args,
            output_root=output_dir,
        )
        manifest["model_outputs"][classifier_name] = model_manifest
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def main(program_start_logged: bool = False) -> None:
    """Execute staged validation and best-stage selection."""
    if not program_start_logged:
        print(f"[{iso_now()}] program start: rn_screener.staged_validation", flush=True)
    args = parse_args()
    output_dir = resolve_output_root(args.output_dir)
    manifest = run_staged_validation_experiment(args.positive_input, args.negative_dir, output_dir, args)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
