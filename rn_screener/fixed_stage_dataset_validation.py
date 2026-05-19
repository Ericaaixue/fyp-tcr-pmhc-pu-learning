"""Run fixed-stage validation across all reliable-negative benchmark datasets."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

from rn_screener.staged_validation import (
    aggregate_stage_history,
    baseline_probabilities,
    build_split_frame,
    build_feature_transformer,
    compute_metrics,
    fit_model_to_stage,
    iso_now,
    plot_curves,
    prediction_frame,
    predicted_scores,
    save_stage_checkpoint,
    select_best_stage,
    stage_size_for_model,
    summarize_split,
    train_one_stage,
    write_json,
)
from rn_screener.validation import (
    POSITIVE_INPUT,
    DatasetDefinition,
    audit_overlap,
    build_ranking_summary,
    configure_plot_fonts,
    discover_negative_datasets,
    format_duration,
    load_matplotlib_pyplot,
    load_negative_frame,
    load_positive_frame,
    resolve_runtime_n_jobs,
    save_figure,
    summarize_fold_metrics,
    validate_optional_classifier_dependencies,
)

try:
    from xgboost import XGBClassifier
except ModuleNotFoundError:
    XGBClassifier = None


DEFAULT_NEGATIVE_DIR = Path("rn_sampling_strategies_50k_29")
SUPPORTED_CLASSIFIERS = ["logistic", "complement_nb", "random_forest", "xgboost"]
DEFAULT_CLASSIFIERS = ["logistic", "complement_nb", "random_forest"]
FEATURE_SETS = ["all", "tcr_only", "no_shortcuts"]
STAGED_CONFIG_KEYS = [
    "feature_set",
    "random_seed",
    "inner_val_fraction",
    "positive_cdr3b_col",
    "positive_peptide_col",
    "positive_hla_col",
    "negative_cdr3b_col",
    "negative_peptide_col",
    "negative_hla_col",
    "cdr3b_ngram_min",
    "cdr3b_ngram_max",
    "peptide_ngram_min",
    "peptide_ngram_max",
    "hla_ngram_min",
    "hla_ngram_max",
    "min_df",
    "logistic_c",
    "logistic_iter_per_stage",
    "nb_alpha",
    "rf_trees_per_stage",
    "rf_max_depth",
    "rf_min_samples_leaf",
    "rf_max_samples",
    "xgb_rounds_per_stage",
    "xgb_max_depth",
    "xgb_learning_rate",
    "xgb_tree_method",
    "xgb_device",
]
STRATEGY_COLORS = {
    "random": "#4d68c8",
    "topk": "#b64f46",
    "score_proportional": "#5c7faa",
    "peptide_balanced": "#5a9494",
    "hla_peptide_balanced": "#d2aa43",
}
STRATEGY_LABELS = {
    "random": "random",
    "topk": "top-k",
    "score_proportional": "score-proportional",
    "peptide_balanced": "peptide-balanced",
    "hla_peptide_balanced": "HLA-peptide-balanced",
}
METHOD_LABELS = {
    "global_random": "global random",
    "biased_svm": "biased-SVM",
    "knn": "kNN",
    "nnpu": "nnPU",
    "rocchio": "Rocchio",
    "spy": "Spy",
    "upu": "uPU",
    "weighted_logistic": "weighted LR",
}
ROW_SPECS = [
    ("Score-guided sampling", ["topk", "score_proportional"]),
    ("Distribution-balanced sampling", ["peptide_balanced", "hla_peptide_balanced"]),
]


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def log_event(message: str, log_path: Path | None = None) -> None:
    line = f"[{iso_now()}] {message}"
    print(line, flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


@dataclass
class FixedStageValidationProgress:
    total_steps: int
    output_dir: Path
    enabled: bool = True
    started_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    started_monotonic: float = field(default_factory=time.monotonic)
    completed_steps: int = 0
    current_classifier: str = ""
    current_dataset: str = ""
    current_fold_id: int = 0
    classifier_index: int = 0
    classifier_total: int = 0
    dataset_index: int = 0
    dataset_total: int = 0
    stage: str = "starting"

    @property
    def status_path(self) -> Path:
        return self.output_dir / "progress.json"

    def snapshot(self, completed: bool = False) -> dict[str, Any]:
        elapsed_seconds = time.monotonic() - self.started_monotonic
        remaining_steps = max(self.total_steps - self.completed_steps, 0)
        eta_seconds = (elapsed_seconds / self.completed_steps) * remaining_steps if self.completed_steps else None
        percent = (100.0 * self.completed_steps / self.total_steps) if self.total_steps else 100.0
        return {
            "started_at": self.started_at,
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "completed": bool(completed),
            "stage": self.stage,
            "completed_steps": int(self.completed_steps),
            "total_steps": int(self.total_steps),
            "percent_complete": round(percent, 3),
            "elapsed_seconds": round(elapsed_seconds, 3),
            "eta_seconds": None if eta_seconds is None else round(eta_seconds, 3),
            "classifier_index": int(self.classifier_index),
            "classifier_total": int(self.classifier_total),
            "current_classifier": self.current_classifier,
            "dataset_index": int(self.dataset_index),
            "dataset_total": int(self.dataset_total),
            "current_dataset": self.current_dataset,
            "current_fold_id": int(self.current_fold_id),
        }

    def write_status(self, completed: bool = False) -> None:
        self.status_path.write_text(json.dumps(self.snapshot(completed), indent=2), encoding="utf-8")

    def render(self, completed: bool = False) -> None:
        if not self.enabled:
            return
        progress = (self.completed_steps / self.total_steps) if self.total_steps else 1.0
        bar_width = 28
        filled = min(bar_width, int(progress * bar_width))
        bar = "#" * filled + "-" * (bar_width - filled)
        elapsed_seconds = time.monotonic() - self.started_monotonic
        eta_seconds = (
            (elapsed_seconds / self.completed_steps) * (self.total_steps - self.completed_steps)
            if self.completed_steps
            else None
        )
        classifier_part = (
            f"{self.classifier_index}/{self.classifier_total} {self.current_classifier}"
            if self.current_classifier
            else "initializing"
        )
        dataset_part = (
            f"{self.dataset_index}/{self.dataset_total} {self.current_dataset}"
            if self.current_dataset
            else "waiting"
        )
        message = (
            f"\r[{bar}] {self.completed_steps}/{self.total_steps} "
            f"({progress * 100:5.1f}%) "
            f"elapsed={format_duration(elapsed_seconds)} "
            f"eta={format_duration(eta_seconds)} "
            f"classifier={classifier_part} dataset={dataset_part} fold={self.current_fold_id or '-'}"
        )
        sys.stdout.write(message)
        if completed:
            sys.stdout.write("\n")
        sys.stdout.flush()

    def set_classifier(self, classifier_name: str, classifier_index: int, classifier_total: int) -> None:
        self.current_classifier = classifier_name
        self.classifier_index = classifier_index
        self.classifier_total = classifier_total
        self.current_dataset = ""
        self.current_fold_id = 0
        self.stage = "running"
        self.write_status(completed=False)
        self.render(completed=False)

    def begin_fold(self, dataset_name: str, dataset_index: int, dataset_total: int, fold_id: int) -> None:
        self.current_dataset = dataset_name
        self.dataset_index = dataset_index
        self.dataset_total = dataset_total
        self.current_fold_id = fold_id
        self.stage = "running"
        self.write_status(completed=False)
        self.render(completed=False)

    def advance(self) -> None:
        self.completed_steps += 1
        self.write_status(completed=False)
        self.render(completed=False)

    def finish(self) -> None:
        self.completed_steps = self.total_steps
        self.stage = "completed"
        self.write_status(completed=True)
        self.render(completed=True)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for fixed-stage dataset validation."""
    parser = argparse.ArgumentParser(
        description=(
            "Reuse the fixed best stage from staged training and rerun dataset-level "
            "5-fold validation across reliable-negative datasets."
        )
    )
    parser.add_argument("--staged-run-dir", type=Path, required=True)
    parser.add_argument("--positive-input", type=Path, default=POSITIVE_INPUT)
    parser.add_argument("--negative-dir", type=Path, default=DEFAULT_NEGATIVE_DIR)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument(
        "--exclude-random-baseline",
        action="store_true",
        help="Exclude the random baseline dataset and run only the other reliable-negative benchmark datasets.",
    )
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
    parser.add_argument(
        "--override-fixed-stage",
        type=int,
        default=None,
        help=(
            "Ignore the staged-run selected best stage and force every requested classifier "
            "to use the same fixed stage count. Useful when generating matched stage-10 "
            "training curves across all benchmark datasets."
        ),
    )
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
        help="Tree construction algorithm for fixed-stage XGBoost validation.",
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
    parser.add_argument(
        "--save-stage-artifacts",
        action="store_true",
        help=(
            "Save per-stage train/validation history, checkpoints, fold-level logs, "
            "and dataset-level training curves in addition to the fixed-stage summary tables."
        ),
    )
    parser.add_argument(
        "--stage-artifact-mode",
        default="full",
        choices=["full", "summary"],
        help=(
            "Artifact detail level when --save-stage-artifacts is enabled. "
            "'full' preserves fold-level split/checkpoint/eval files; "
            "'summary' keeps only aggregate stage-history tables and training curves."
        ),
    )
    parser.add_argument(
        "--curve-stage-axis-max",
        type=int,
        default=10,
        help="Maximum stage value shown on training-curve x-axes when stage artifacts are saved.",
    )
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def ensure_args(args: argparse.Namespace) -> None:
    if args.n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    inner_val_fraction = float(getattr(args, "inner_val_fraction", 0.2))
    if not 0.0 < inner_val_fraction < 0.5:
        raise ValueError("inner_val_fraction must be between 0 and 0.5.")
    override_fixed_stage = getattr(args, "override_fixed_stage", None)
    if override_fixed_stage is not None and int(override_fixed_stage) <= 0:
        raise ValueError("override_fixed_stage must be positive when provided.")
    curve_stage_axis_max = int(getattr(args, "curve_stage_axis_max", 10))
    if curve_stage_axis_max <= 0:
        raise ValueError("curve_stage_axis_max must be positive.")
    if args.xgb_device == "cuda" and args.xgb_tree_method == "exact":
        raise ValueError("XGBoost with xgb_device='cuda' does not support xgb_tree_method='exact'. Use 'hist'.")


def save_full_stage_artifacts(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "save_stage_artifacts", False)) and str(
        getattr(args, "stage_artifact_mode", "full")
    ).lower() == "full"


def resolve_output_dir(output_dir: Path | None) -> Path:
    if output_dir is not None:
        return output_dir
    return Path("dataset_level_validation_outputs") / f"fixed_stage_validation_{timestamp()}"


def resolve_manifest_path(base_dir: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (base_dir / path).resolve()


def load_staged_manifest(path: Path) -> dict[str, Any]:
    manifest_path = path / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Staged run manifest not found: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def load_reference_fold_config(staged_run_dir: Path, staged_manifest: dict[str, Any], classifiers: Iterable[str]) -> dict[str, Any]:
    requested = list(classifiers)

    def candidate_model_dirs(classifier_name: str) -> list[Path]:
        candidate_roots: list[Path] = []
        payload = staged_manifest.get("model_outputs", {}).get(classifier_name)
        if payload is not None:
            raw_model_dir = str(payload.get("model_dir", ""))
            if raw_model_dir:
                try:
                    candidate_roots.append(resolve_manifest_path(staged_run_dir, raw_model_dir))
                except Exception:
                    pass
        candidate_roots.append((staged_run_dir / classifier_name).resolve())
        return candidate_roots

    for classifier_name in classifiers:
        for model_dir in candidate_model_dirs(classifier_name):
            if not model_dir.exists():
                continue
            candidates = sorted(model_dir.glob("datasets/*/fold_1/metadata/fold_config.json"))
            if not candidates:
                candidates = sorted(model_dir.rglob("fold_config.json"))
            if candidates:
                return json.loads(candidates[0].read_text(encoding="utf-8"))

    fallback_names = [
        name for name in staged_manifest.get("model_outputs", {}).keys() if name not in requested
    ]
    for classifier_name in fallback_names:
        for model_dir in candidate_model_dirs(classifier_name):
            if not model_dir.exists():
                continue
            candidates = sorted(model_dir.glob("datasets/*/fold_1/metadata/fold_config.json"))
            if not candidates:
                candidates = sorted(model_dir.rglob("fold_config.json"))
            if candidates:
                return json.loads(candidates[0].read_text(encoding="utf-8"))
    raise FileNotFoundError(
        "Could not find a fold_config.json under the staged run outputs for the requested classifiers."
    )


def apply_staged_config(args: argparse.Namespace, staged_config: dict[str, Any]) -> argparse.Namespace:
    runtime_args = argparse.Namespace(**vars(args))
    for key in STAGED_CONFIG_KEYS:
        if key in staged_config:
            setattr(runtime_args, key, staged_config[key])
    runtime_args.allow_windows_parallel = bool(getattr(args, "allow_windows_parallel", False))
    runtime_args.n_jobs = resolve_runtime_n_jobs(
        int(args.n_jobs),
        bool(getattr(runtime_args, "allow_windows_parallel", False)),
    )
    return runtime_args


def build_fixed_stage_xgboost_estimator(args: argparse.Namespace, seed: int, total_rounds: int) -> Any:
    if XGBClassifier is None:
        raise RuntimeError("Classifier 'xgboost' requires xgboost in the active Python environment.")
    return XGBClassifier(
        n_estimators=total_rounds,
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


def fit_fixed_stage_xgboost_estimator(
    x_train: Any,
    y_train: np.ndarray,
    args: argparse.Namespace,
    seed: int,
    fixed_stage: int,
) -> Any:
    total_rounds = stage_size_for_model("xgboost", fixed_stage, args)
    model = build_fixed_stage_xgboost_estimator(args=args, seed=seed, total_rounds=total_rounds)
    model.fit(x_train, y_train, verbose=False)
    return model


def choose_best_stage(stage_summary_path: Path) -> tuple[int, float]:
    frame = pd.read_csv(stage_summary_path, encoding="utf-8-sig")
    if frame.empty:
        raise ValueError(f"No rows found in {stage_summary_path}")
    frame["stage"] = pd.to_numeric(frame["stage"], errors="coerce")
    frame["val_mcc_mean"] = pd.to_numeric(frame["val_mcc_mean"], errors="coerce")
    frame = frame.dropna(subset=["stage", "val_mcc_mean"]).copy()
    frame = frame.loc[frame["stage"].astype(int) > 0].copy()
    if frame.empty:
        raise ValueError(f"No trained stage rows found in {stage_summary_path}")
    frame = frame.sort_values(["val_mcc_mean", "stage"], ascending=[False, True]).reset_index(drop=True)
    row = frame.iloc[0]
    return int(row["stage"]), float(row["val_mcc_mean"])


def fixed_stage_manifest(
    staged_run_dir: Path,
    staged_manifest: dict[str, Any],
    classifiers: list[str],
    override_fixed_stage: int | None = None,
) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for classifier_name in classifiers:
        model_payload = staged_manifest.get("model_outputs", {}).get(classifier_name)
        if model_payload is None and override_fixed_stage is None:
            raise ValueError(f"Classifier '{classifier_name}' was not found in the staged run manifest.")
        if override_fixed_stage is None:
            if model_payload is None:
                raise ValueError(f"Classifier '{classifier_name}' was not found in the staged run manifest.")
            stage_summary_path = resolve_manifest_path(staged_run_dir, str(model_payload["stage_summary_overall"]))
            best_stage, best_val_mcc = choose_best_stage(stage_summary_path)
            selection_source = "staged_validation_best_stage"
        else:
            best_stage = int(override_fixed_stage)
            best_val_mcc = float("nan")
            selection_source = "override_fixed_stage"
            stage_summary_path = None if model_payload is None else resolve_manifest_path(
                staged_run_dir, str(model_payload["stage_summary_overall"])
            )
        rows[classifier_name] = {
            "best_stage": int(best_stage),
            "best_val_mcc_mean": float(best_val_mcc),
            "stage_summary_overall": None if stage_summary_path is None else str(stage_summary_path),
            "selection_source": selection_source,
        }
    return rows


def build_splitter(n_splits: int, seed: int) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def dataset_manifest_row(definition: DatasetDefinition) -> dict[str, str]:
    return {
        "name": definition.name,
        "path": str(definition.path),
        "source_method": definition.source_method,
        "strategy": definition.strategy,
    }


def fold_metric_row(
    definition: DatasetDefinition,
    classifier_name: str,
    feature_set: str,
    seed: int,
    fold_id: int,
    fixed_stage: int,
    stage_size: int,
    train_rows: int,
    test_rows: int,
    train_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    audit: dict[str, int],
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> dict[str, Any]:
    return {
        "strategy_name": definition.name,
        "pu_method": definition.source_method,
        "sampling_strategy": definition.strategy,
        "classifier": classifier_name,
        "split_mode": "stratified",
        "feature_set": feature_set,
        "seed": int(seed),
        "repeat_id": 1,
        "fold_id": int(fold_id),
        "fixed_stage": int(fixed_stage),
        "fixed_stage_size": int(stage_size),
        "n_train": int(train_rows),
        "n_test": int(test_rows),
        "n_train_pos": int(np.sum(y_train == 1)),
        "n_train_neg": int(np.sum(y_train == 0)),
        "n_test_pos": int(np.sum(y_test == 1)),
        "n_test_neg": int(np.sum(y_test == 0)),
        "roc_auc": float(test_metrics["roc_auc"]),
        "pr_auc": float(test_metrics["pr_auc"]),
        "accuracy": float(test_metrics["accuracy"]),
        "bal_acc": float(test_metrics["bal_acc"]),
        "precision": float(test_metrics["precision"]),
        "recall": float(test_metrics["recall"]),
        "specificity": float(test_metrics["specificity"]),
        "f1": float(test_metrics["f1"]),
        "mcc": float(test_metrics["mcc"]),
        "brier_score": float(test_metrics["brier_score"]),
        "loss": float(test_metrics["loss"]),
        "train_loss": float(train_metrics["loss"]),
        "train_accuracy": float(train_metrics["accuracy"]),
        "train_mcc": float(train_metrics["mcc"]),
        "train_pr_auc": float(train_metrics["pr_auc"]),
        "train_roc_auc": float(train_metrics["roc_auc"]),
        "train_f1": float(train_metrics["f1"]),
        "train_precision": float(train_metrics["precision"]),
        "train_recall": float(train_metrics["recall"]),
        "tn": int(test_metrics["tn"]),
        "fp": int(test_metrics["fp"]),
        "fn": int(test_metrics["fn"]),
        "tp": int(test_metrics["tp"]),
        **audit,
    }


def fixed_stage_history_row(
    definition: DatasetDefinition,
    classifier_name: str,
    feature_set: str,
    fold_id: int,
    seed: int,
    stage_id: int,
    stage_size: int,
    train_rows: int,
    val_rows: int,
    epoch_time_sec: float,
    train_metrics: dict[str, Any],
    val_metrics: dict[str, Any],
    is_reference_stage: bool,
) -> dict[str, Any]:
    return {
        "dataset_name": definition.name,
        "pu_method": definition.source_method,
        "sampling_strategy": definition.strategy,
        "classifier": classifier_name,
        "feature_set": feature_set,
        "fold_id": int(fold_id),
        "stage": int(stage_id),
        "stage_size": int(stage_size),
        "seed": int(seed),
        "train_rows": int(train_rows),
        "val_rows": int(val_rows),
        "epoch_time_sec": float(epoch_time_sec),
        "train_loss": float(train_metrics["loss"]),
        "val_loss": float(val_metrics["loss"]),
        "train_accuracy": float(train_metrics["accuracy"]),
        "val_accuracy": float(val_metrics["accuracy"]),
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
        "train_f1": float(train_metrics["f1"]),
        "val_f1": float(val_metrics["f1"]),
        "train_brier_score": float(train_metrics["brier_score"]),
        "val_brier_score": float(val_metrics["brier_score"]),
        "is_best": 0,
        "is_reference_stage": int(is_reference_stage),
    }


def fixed_stage_total_steps(
    dataset_count: int,
    fixed_stages: dict[str, Any],
    classifier_names: list[str],
    n_splits: int,
    save_stage_artifacts: bool,
) -> int:
    if not save_stage_artifacts:
        return max(1, dataset_count * len(classifier_names) * n_splits)
    steps = 0
    for classifier_name in classifier_names:
        fixed_stage = int(fixed_stages[classifier_name]["best_stage"])
        steps += dataset_count * n_splits * (fixed_stage + 2)
    return max(1, steps)


def validate_summary_columns(frame: pd.DataFrame, metric: str) -> None:
    required = {
        "strategy_name",
        "pu_method",
        "sampling_strategy",
        f"{metric}_mean",
        f"{metric}_std",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns for plotting {metric}: {', '.join(missing)}")


def metric_config(metric: str) -> dict[str, str]:
    if metric == "pr_auc":
        return {
            "mean_column": "pr_auc_mean",
            "std_column": "pr_auc_std",
            "title_label": "PR-AUC",
            "ylabel": "Mean PR-AUC",
            "baseline_label": "random baseline PR-AUC",
            "output_name": "plot_summary_prauc_mean_std_reference_style.png",
        }
    return {
        "mean_column": "mcc_mean",
        "std_column": "mcc_std",
        "title_label": "MCC",
        "ylabel": "Mean MCC",
        "baseline_label": "random baseline MCC",
        "output_name": "plot_summary_mcc_mean_std_reference_style.png",
    }


def aggregate_summary(frame: pd.DataFrame, metric: str) -> pd.DataFrame:
    config = metric_config(metric)
    validate_summary_columns(frame, metric)
    data = frame.dropna(subset=[config["mean_column"]]).copy()
    if data.empty:
        raise ValueError(f"summary_metrics.csv does not contain any non-null {config['mean_column']} values")
    return (
        data.groupby(["strategy_name", "pu_method", "sampling_strategy"], as_index=False)
        .agg(metric_mean=(config["mean_column"], "mean"), metric_std=(config["std_column"], "mean"))
        .fillna({"metric_std": 0.0})
    )


def baseline_row(frame: pd.DataFrame) -> dict[str, Any] | None:
    baseline = frame[
        (frame["pu_method"].astype(str) == "global_random") & (frame["sampling_strategy"].astype(str) == "random")
    ]
    if baseline.empty:
        return None
    row = baseline.iloc[0]
    return {
        "label": "global random\nbaseline",
        "mean": float(row["metric_mean"]),
        "std": float(row["metric_std"]),
        "strategy": "random",
    }


def build_plot_rows(frame: pd.DataFrame, strategies: list[str]) -> list[dict[str, Any]]:
    subset = frame[frame["sampling_strategy"].astype(str).isin(strategies)].copy()
    rows: list[dict[str, Any]] = []
    for row in subset.itertuples(index=False):
        method_label = METHOD_LABELS.get(str(row.pu_method), str(row.pu_method))
        strategy_label = STRATEGY_LABELS[str(row.sampling_strategy)]
        rows.append(
            {
                "label": f"{method_label}\n{strategy_label}",
                "mean": float(row.metric_mean),
                "std": float(row.metric_std),
                "strategy": str(row.sampling_strategy),
            }
        )
    rows.sort(key=lambda item: item["mean"], reverse=True)
    return rows


def annotate_bar(ax: Any, x: float, mean: float, std: float) -> None:
    label_y = max(0.05, mean - std - 0.08)
    if label_y > mean - 0.035:
        label_y = max(0.03, mean * 0.55)
    ax.text(
        x,
        label_y,
        f"{mean:.3f}",
        rotation=90,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#1f2937",
        fontweight="bold",
        zorder=5,
    )


def style_axis(ax: Any, title: str, baseline: float | None, ylabel: str, baseline_label: str) -> None:
    ax.set_title(title, fontsize=20, fontweight="bold", pad=10)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_ylim(-0.08, 1.05)
    ax.grid(axis="y", color="#dbe3f1", linewidth=1.0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9ca3af")
    ax.spines["bottom"].set_color("#9ca3af")
    if baseline is not None:
        ax.axhline(baseline, color="#7095ff", linewidth=1.6, linestyle=(0, (5, 4)), zorder=1)
        ax.text(
            0.98,
            baseline + 0.012,
            f"{baseline_label} = {baseline:.3f}",
            color="#4f74dd",
            fontsize=11,
            fontweight="bold",
            ha="right",
            va="bottom",
            transform=ax.get_yaxis_transform(),
        )


def plot_metric_reference_style(
    summary_metrics: pd.DataFrame,
    classifier_name: str,
    output_path: Path,
    metric: str,
) -> Path:
    config = metric_config(metric)
    aggregated = aggregate_summary(summary_metrics, metric)
    baseline = baseline_row(aggregated)

    plt = load_matplotlib_pyplot()
    configure_plot_fonts(plt)
    fig, axes = plt.subplots(2, 1, figsize=(14.5, 12.5))
    fig.patch.set_facecolor("white")

    legend_handles = []
    for strategy in STRATEGY_LABELS:
        handle = plt.Rectangle(
            (0, 0),
            1,
            1,
            facecolor=STRATEGY_COLORS[strategy],
            edgecolor="#444444",
            linewidth=0.8,
        )
        legend_handles.append(handle)

    fig.suptitle(
        f"Mean {config['title_label']} by reliable-negative dataset ({classifier_name})",
        fontsize=18,
        fontweight="bold",
        y=0.972,
    )
    fig.legend(
        legend_handles,
        [STRATEGY_LABELS[key] for key in STRATEGY_LABELS],
        title="Sampling strategy",
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.952),
        frameon=False,
        fontsize=11,
        title_fontsize=12.5,
        handlelength=1.2,
    )

    for ax, (row_title, strategies) in zip(axes, ROW_SPECS):
        rows = build_plot_rows(aggregated, strategies)
        if baseline is not None:
            rows = [baseline] + rows
        x_positions = list(range(len(rows)))
        means = [row["mean"] for row in rows]
        stds = [row["std"] for row in rows]
        labels = [row["label"] for row in rows]
        colors = [STRATEGY_COLORS[row["strategy"]] for row in rows]

        ax.bar(
            x_positions,
            means,
            yerr=stds,
            capsize=3,
            color=colors,
            edgecolor="#444444",
            linewidth=0.8,
            error_kw={"elinewidth": 1.0, "ecolor": "#555555", "capthick": 1.0},
            zorder=3,
        )
        for x, mean, std in zip(x_positions, means, stds):
            annotate_bar(ax, float(x), mean, std)
        ax.set_xticks(x_positions, labels, rotation=60, ha="right", rotation_mode="anchor")
        style_axis(ax, row_title, None if baseline is None else baseline["mean"], config["ylabel"], config["baseline_label"])

    footer_text = (
        f"Dataset: random first in each row; PU-guided datasets sorted by mean {config['title_label']} within the row"
        if baseline is not None
        else f"Datasets sorted by mean {config['title_label']} within each row"
    )
    fig.text(
        0.5,
        0.03,
        footer_text,
        ha="center",
        va="center",
        fontsize=11.5,
        color="#374151",
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.03, 0.07, 0.98, 0.925), h_pad=2.6)
    return save_figure(plt, fig, output_path)


def prepare_fixed_stage_split(
    definition: DatasetDefinition,
    data: pd.DataFrame,
    outer_train_index: np.ndarray,
    outer_test_index: np.ndarray,
    args: argparse.Namespace,
    classifier_dir: Path,
    fold_id: int,
    inner_seed: int,
    save_full_artifacts: bool,
) -> tuple[Path, pd.DataFrame, pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, pd.DataFrame]:
    fold_dir = classifier_dir / "datasets" / definition.name / f"fold_{fold_id}"
    split_dir = fold_dir / "split"
    checkpoints_dir = fold_dir / "checkpoints"
    logs_dir = fold_dir / "logs"
    eval_dir = fold_dir / "eval"
    metadata_dir = fold_dir / "metadata"
    if save_full_artifacts:
        for directory in [split_dir, checkpoints_dir, logs_dir, eval_dir, metadata_dir]:
            directory.mkdir(parents=True, exist_ok=True)

    outer_train_data = data.iloc[outer_train_index].reset_index(drop=True)
    outer_test_data = data.iloc[outer_test_index].reset_index(drop=True)
    x_outer_train = outer_train_data[["CDR3b", "Peptide", "HLA"]]
    y_outer_train = outer_train_data["label"].to_numpy(dtype=np.int8)
    class_counts = np.bincount(y_outer_train.astype(int), minlength=2)
    if class_counts.min() < 2:
        raise ValueError(
            f"{definition.name} fold={fold_id} does not have enough class rows for inner validation split: {class_counts.tolist()}"
        )

    inner_splitter = StratifiedShuffleSplit(n_splits=1, test_size=args.inner_val_fraction, random_state=inner_seed)
    inner_train_rel, inner_val_rel = next(inner_splitter.split(x_outer_train, y_outer_train))
    inner_train_index = outer_train_index[inner_train_rel]
    inner_val_index = outer_train_index[inner_val_rel]
    if save_full_artifacts:
        split_df = build_split_frame(data, outer_train_index, outer_test_index, inner_train_index, inner_val_index)
        split_df.to_csv(split_dir / "split_ids.csv", index=False, encoding="utf-8-sig")
        write_json(split_dir / "split_summary.json", summarize_split(split_df))

    inner_train_data = outer_train_data.iloc[inner_train_rel].reset_index(drop=True)
    inner_val_data = outer_train_data.iloc[inner_val_rel].reset_index(drop=True)
    x_inner_train = inner_train_data[["CDR3b", "Peptide", "HLA"]]
    y_inner_train = y_outer_train[inner_train_rel]
    x_inner_val = inner_val_data[["CDR3b", "Peptide", "HLA"]]
    y_inner_val = y_outer_train[inner_val_rel]
    return fold_dir, inner_train_data, x_inner_train, y_inner_train, inner_val_data, y_inner_val, outer_test_data


def collect_stage_artifacts_for_fold(
    classifier_name: str,
    definition: DatasetDefinition,
    data: pd.DataFrame,
    outer_train_index: np.ndarray,
    outer_test_index: np.ndarray,
    args: argparse.Namespace,
    classifier_dir: Path,
    fixed_stage: int,
    fold_id: int,
    inner_seed: int,
    classifier_log_path: Path,
    progress: FixedStageValidationProgress,
) -> dict[str, Any]:
    save_full_artifacts = save_full_stage_artifacts(args)
    fold_dir, inner_train_data, x_inner_train, y_inner_train, inner_val_data, y_inner_val, _outer_test_data = prepare_fixed_stage_split(
        definition=definition,
        data=data,
        outer_train_index=outer_train_index,
        outer_test_index=outer_test_index,
        args=args,
        classifier_dir=classifier_dir,
        fold_id=fold_id,
        inner_seed=inner_seed,
        save_full_artifacts=save_full_artifacts,
    )
    checkpoints_dir = fold_dir / "checkpoints"
    logs_dir = fold_dir / "logs"
    eval_dir = fold_dir / "eval"
    metadata_dir = fold_dir / "metadata"

    inner_transformer = build_feature_transformer(args)
    x_inner_train_matrix = inner_transformer.fit_transform(x_inner_train)
    x_inner_val_matrix = inner_transformer.transform(inner_val_data[["CDR3b", "Peptide", "HLA"]])
    if save_full_artifacts:
        joblib.dump(inner_transformer, checkpoints_dir / "inner_feature_transformer.joblib", compress=3)

    history_rows: list[dict[str, Any]] = []
    estimator = None
    reference_val_predictions: pd.DataFrame | None = None
    reference_val_metrics: dict[str, Any] | None = None
    best_val_mcc = -float("inf")
    best_stage = 0

    stage0_train_prob = baseline_probabilities(y_inner_train)
    stage0_val_prob = baseline_probabilities(y_inner_val)
    stage0_row = fixed_stage_history_row(
        definition=definition,
        classifier_name=classifier_name,
        feature_set=args.feature_set,
        fold_id=fold_id,
        seed=inner_seed,
        stage_id=0,
        stage_size=0,
        train_rows=len(y_inner_train),
        val_rows=len(y_inner_val),
        epoch_time_sec=0.0,
        train_metrics=compute_metrics(y_inner_train, stage0_train_prob),
        val_metrics=compute_metrics(y_inner_val, stage0_val_prob),
        is_reference_stage=False,
    )
    history_rows.append(stage0_row)
    progress.advance()

    for stage_id in range(1, fixed_stage + 1):
        stage_start = time.monotonic()
        estimator = train_one_stage(classifier_name, estimator, x_inner_train_matrix, y_inner_train, args, inner_seed)
        train_prob = predicted_scores(estimator, x_inner_train_matrix)
        val_prob = predicted_scores(estimator, x_inner_val_matrix)
        train_metrics = compute_metrics(y_inner_train, train_prob)
        val_metrics = compute_metrics(y_inner_val, val_prob)
        elapsed = time.monotonic() - stage_start
        stage_size = stage_size_for_model(classifier_name, stage_id, args)
        stage_row = fixed_stage_history_row(
            definition=definition,
            classifier_name=classifier_name,
            feature_set=args.feature_set,
            fold_id=fold_id,
            seed=inner_seed,
            stage_id=stage_id,
            stage_size=stage_size,
            train_rows=len(y_inner_train),
            val_rows=len(y_inner_val),
            epoch_time_sec=elapsed,
            train_metrics=train_metrics,
            val_metrics=val_metrics,
            is_reference_stage=(stage_id == fixed_stage),
        )
        if (val_metrics["mcc"] > best_val_mcc) or (
            np.isclose(float(val_metrics["mcc"]), float(best_val_mcc), rtol=0.0, atol=1e-12) and stage_id < best_stage
        ):
            for previous in history_rows:
                previous["is_best"] = 0
            stage_row["is_best"] = 1
            best_val_mcc = float(val_metrics["mcc"])
            best_stage = int(stage_id)
        if stage_id == fixed_stage:
            reference_val_predictions = prediction_frame(inner_val_data, y_inner_val, val_prob)
            reference_val_metrics = {
                **val_metrics,
                "stage": int(stage_id),
                "stage_size": int(stage_size),
                "fold_id": int(fold_id),
            }
            if save_full_artifacts:
                save_stage_checkpoint(
                    checkpoints_dir / "reference_inner_stage.joblib",
                    estimator,
                    classifier_name,
                    stage_id,
                    inner_seed,
                    stage_size,
                )
        history_rows.append(stage_row)
        if save_full_artifacts:
            save_stage_checkpoint(
                checkpoints_dir / f"stage_{stage_id:02d}.joblib",
                estimator,
                classifier_name,
                stage_id,
                inner_seed,
                stage_size,
            )
        log_event(
            (
                f"dataset={definition.name} fold={fold_id}/{args.n_splits} "
                f"stage={stage_id}/{fixed_stage} train_mcc={train_metrics['mcc']:.4f} "
                f"val_mcc={val_metrics['mcc']:.4f}"
            ),
            classifier_log_path,
        )
        progress.advance()

    if reference_val_predictions is None or reference_val_metrics is None:
        raise RuntimeError(f"{definition.name} fold={fold_id} did not produce fixed-stage validation artifacts.")

    observed_selection = select_best_stage(history_rows)
    if save_full_artifacts:
        pd.DataFrame(history_rows).to_csv(logs_dir / "history.csv", index=False, encoding="utf-8-sig")
        write_json(
            metadata_dir / "reference_stage.json",
            {
                "classifier": classifier_name,
                "dataset_name": definition.name,
                "feature_set": args.feature_set,
                "fold_id": int(fold_id),
                "reference_fixed_stage": int(fixed_stage),
                "reference_fixed_stage_size": int(stage_size_for_model(classifier_name, fixed_stage, args)),
                "selection_rule": "fixed stage imported from staged validation reference run",
                "observed_best_stage": int(observed_selection["selected_stage"]),
                "observed_best_val_mcc": float(observed_selection["best_val_mcc"]),
                "observed_best_val_loss": float(observed_selection["best_val_loss"]),
                "checkpoint": str(checkpoints_dir / "reference_inner_stage.joblib"),
            },
        )
        write_json(metadata_dir / "fold_config.json", vars(args))
        reference_val_predictions.to_csv(eval_dir / "reference_stage_val_predictions.csv", index=False, encoding="utf-8-sig")
        write_json(eval_dir / "reference_stage_val_metrics.json", reference_val_metrics)
    return {
        "history_rows": history_rows,
        "observed_selection": observed_selection,
    }


def run_classifier_validation(
    classifier_name: str,
    fixed_stage: int,
    positive_frame: pd.DataFrame,
    datasets: list[DatasetDefinition],
    args: argparse.Namespace,
    output_dir: Path,
    progress: FixedStageValidationProgress,
    classifier_index: int,
    classifier_total: int,
    log_path: Path,
) -> dict[str, Any]:
    classifier_dir = output_dir / classifier_name
    classifier_dir.mkdir(parents=True, exist_ok=True)
    classifier_log_path = classifier_dir / "validation_progress.log"
    log_event(
        f"starting fixed-stage validation for classifier={classifier_name}, fixed_stage={fixed_stage}",
        log_path,
    )
    log_event(
        f"starting fixed-stage validation for classifier={classifier_name}, fixed_stage={fixed_stage}",
        classifier_log_path,
    )
    if bool(getattr(args, "save_stage_artifacts", False)):
        artifact_detail = (
            "saving full fold-level stage artifacts"
            if save_full_stage_artifacts(args)
            else "saving aggregate-only stage artifacts"
        )
        log_event(
            f"classifier={classifier_name}: {artifact_detail}, stage_artifact_mode={getattr(args, 'stage_artifact_mode', 'full')}",
            classifier_log_path,
        )
    if classifier_name == "xgboost" and not bool(getattr(args, "save_stage_artifacts", False)):
        total_rounds = stage_size_for_model(classifier_name, fixed_stage, args)
        detail = (
            f"using accelerated fixed-stage XGBoost: one-shot training, "
            f"total_rounds={total_rounds}, n_jobs={args.n_jobs}, tree_method={args.xgb_tree_method}"
        )
        log_event(detail, log_path)
        log_event(detail, classifier_log_path)
    progress.set_classifier(classifier_name, classifier_index, classifier_total)

    fold_rows: list[dict[str, Any]] = []
    all_history_rows: list[dict[str, Any]] = []
    seed = int(args.random_seed)
    splitter = build_splitter(args.n_splits, seed)
    stage_size = stage_size_for_model(classifier_name, fixed_stage, args)
    partial_path = classifier_dir / "fold_metrics.partial.csv"

    for dataset_index, definition in enumerate(datasets, start=1):
        log_event(
            f"classifier={classifier_name}: validating dataset {dataset_index}/{len(datasets)} ({definition.name})",
            log_path,
        )
        log_event(
            f"validating dataset {dataset_index}/{len(datasets)} ({definition.name})",
            classifier_log_path,
        )
        negative_frame, _ = load_negative_frame(
            definition=definition,
            cdr3b_column=args.negative_cdr3b_col,
            peptide_column=args.negative_peptide_col,
            hla_column=args.negative_hla_col,
            max_rows=args.max_rows_per_class,
            random_seed=args.random_seed,
        )
        data = pd.concat([positive_frame, negative_frame], ignore_index=True)
        x = data[["CDR3b", "Peptide", "HLA"]]
        y = data["label"].to_numpy(dtype=np.int8)

        for fold_id, (train_index, test_index) in enumerate(splitter.split(x, y), start=1):
            progress.begin_fold(definition.name, dataset_index, len(datasets), fold_id)
            x_train = x.iloc[train_index].reset_index(drop=True)
            x_test = x.iloc[test_index].reset_index(drop=True)
            outer_test_data = data.iloc[test_index].reset_index(drop=True)
            y_train = y[train_index]
            y_test = y[test_index]
            inner_seed = int(args.random_seed + dataset_index * 1000 + fold_id)

            observed_selection: dict[str, Any] | None = None
            if bool(getattr(args, "save_stage_artifacts", False)):
                stage_artifacts = collect_stage_artifacts_for_fold(
                    classifier_name=classifier_name,
                    definition=definition,
                    data=data,
                    outer_train_index=train_index,
                    outer_test_index=test_index,
                    args=args,
                    classifier_dir=classifier_dir,
                    fixed_stage=fixed_stage,
                    fold_id=fold_id,
                    inner_seed=inner_seed,
                    classifier_log_path=classifier_log_path,
                    progress=progress,
                )
                all_history_rows.extend(stage_artifacts["history_rows"])
                observed_selection = dict(stage_artifacts["observed_selection"])

            transformer = build_feature_transformer(args)
            x_train_matrix = transformer.fit_transform(x_train)
            x_test_matrix = transformer.transform(x_test)
            if bool(getattr(args, "save_stage_artifacts", False)):
                fold_dir = classifier_dir / "datasets" / definition.name / f"fold_{fold_id}"
                checkpoints_dir = fold_dir / "checkpoints"
                eval_dir = fold_dir / "eval"
                metadata_dir = fold_dir / "metadata"
                if save_full_stage_artifacts(args):
                    joblib.dump(transformer, checkpoints_dir / "outer_feature_transformer.joblib", compress=3)

            if classifier_name == "xgboost" and not bool(getattr(args, "save_stage_artifacts", False)):
                estimator = fit_fixed_stage_xgboost_estimator(
                    x_train=x_train_matrix,
                    y_train=y_train,
                    args=args,
                    seed=seed,
                    fixed_stage=fixed_stage,
                )
            else:
                estimator = fit_model_to_stage(
                    classifier_name=classifier_name,
                    x_train=x_train_matrix,
                    y_train=y_train,
                    args=args,
                    seed=inner_seed,
                    target_stage=fixed_stage,
                )
            train_prob = np.clip(predicted_scores(estimator, x_train_matrix), 1e-8, 1.0 - 1e-8)
            test_prob = np.clip(predicted_scores(estimator, x_test_matrix), 1e-8, 1.0 - 1e-8)
            train_metrics = compute_metrics(y_train, train_prob)
            test_metrics = compute_metrics(y_test, test_prob)
            audit = audit_overlap(data, train_index, test_index)
            row = fold_metric_row(
                definition=definition,
                classifier_name=classifier_name,
                feature_set=args.feature_set,
                seed=seed,
                fold_id=fold_id,
                fixed_stage=fixed_stage,
                stage_size=stage_size,
                train_rows=len(train_index),
                test_rows=len(test_index),
                train_metrics=train_metrics,
                test_metrics=test_metrics,
                audit=audit,
                y_train=y_train,
                y_test=y_test,
            )
            if observed_selection is not None:
                row["observed_best_stage"] = int(observed_selection["selected_stage"])
                row["observed_best_val_mcc"] = float(observed_selection["best_val_mcc"])
                row["observed_best_val_loss"] = float(observed_selection["best_val_loss"])
            fold_rows.append(row)
            log_event(
                (
                    f"dataset={definition.name} fold={fold_id}/{args.n_splits} "
                    f"test_mcc={test_metrics['mcc']:.4f} "
                    f"test_pr_auc={test_metrics['pr_auc']:.4f} "
                    f"test_roc_auc={test_metrics['roc_auc']:.4f}"
                ),
                classifier_log_path,
            )
            if bool(getattr(args, "save_stage_artifacts", False)):
                if save_full_stage_artifacts(args):
                    save_stage_checkpoint(
                        checkpoints_dir / "final_outer_train_fixed_stage.joblib",
                        estimator,
                        classifier_name,
                        fixed_stage,
                        inner_seed,
                        stage_size,
                    )
                    write_json(
                        eval_dir / "test_metrics.json",
                        {
                            **test_metrics,
                            "fixed_stage": int(fixed_stage),
                            "stage_size": int(stage_size),
                            "fold_id": int(fold_id),
                            "n_test": int(len(y_test)),
                            "n_test_pos": int(np.sum(y_test == 1)),
                            "n_test_neg": int(np.sum(y_test == 0)),
                        },
                    )
                    write_json(
                        eval_dir / "final_outer_train_metrics.json",
                        {
                            **train_metrics,
                            "fixed_stage": int(fixed_stage),
                            "stage_size": int(stage_size),
                            "fold_id": int(fold_id),
                            "n_train": int(len(y_train)),
                        },
                    )
                    prediction_frame(outer_test_data, y_test, test_prob).to_csv(
                        eval_dir / "test_predictions.csv",
                        index=False,
                        encoding="utf-8-sig",
                    )
                    write_json(
                        metadata_dir / "run_status.json",
                        {
                            "completed": True,
                            "updated_at": iso_now(),
                            "classifier": classifier_name,
                            "dataset_name": definition.name,
                            "fold_id": int(fold_id),
                            "fixed_stage": int(fixed_stage),
                        },
                    )
            pd.DataFrame(fold_rows).to_csv(partial_path, index=False, encoding="utf-8-sig")
            progress.advance()

    fold_metrics = (
        pd.DataFrame(fold_rows)
        .sort_values(["sampling_strategy", "strategy_name", "fold_id"])
        .reset_index(drop=True)
    )
    fold_metrics_path = classifier_dir / "fold_metrics.csv"
    fold_metrics.to_csv(fold_metrics_path, index=False, encoding="utf-8-sig")
    if partial_path.exists():
        try:
            partial_path.unlink()
        except PermissionError:
            log_event(f"could not delete partial file due to Windows file-lock behavior: {partial_path}", log_path)

    summary_metrics = summarize_fold_metrics(fold_metrics)
    summary_metrics["fixed_stage"] = int(fixed_stage)
    summary_metrics["fixed_stage_size"] = int(stage_size)
    summary_metrics_path = classifier_dir / "summary_metrics.csv"
    summary_metrics.to_csv(summary_metrics_path, index=False, encoding="utf-8-sig")

    ranking_summary = build_ranking_summary(summary_metrics)
    ranking_summary["fixed_stage"] = int(fixed_stage)
    ranking_summary["fixed_stage_size"] = int(stage_size)
    ranking_summary_path = classifier_dir / "ranking_summary.csv"
    ranking_summary.to_csv(ranking_summary_path, index=False, encoding="utf-8-sig")

    plots: dict[str, str] = {}
    if args.save_plots:
        mcc_path = classifier_dir / "plot_summary_mcc_mean_std_reference_style.png"
        prauc_path = classifier_dir / "plot_summary_prauc_mean_std_reference_style.png"
        plot_metric_reference_style(summary_metrics, classifier_name, mcc_path, "mcc")
        plot_metric_reference_style(summary_metrics, classifier_name, prauc_path, "pr_auc")
        plots = {"mcc": str(mcc_path), "pr_auc": str(prauc_path)}

    stage_outputs: dict[str, Any] = {}
    if bool(getattr(args, "save_stage_artifacts", False)) and all_history_rows:
        aggregate_dir = classifier_dir / "aggregate"
        aggregate_dir.mkdir(parents=True, exist_ok=True)
        stage_history = pd.DataFrame(all_history_rows).sort_values(["dataset_name", "fold_id", "stage"]).reset_index(drop=True)
        stage_history_path = aggregate_dir / "stage_history.csv"
        stage_history.to_csv(stage_history_path, index=False, encoding="utf-8-sig")
        stage_summary_by_dataset, stage_summary_overall = aggregate_stage_history(stage_history)
        stage_summary_by_dataset_path = aggregate_dir / "stage_summary_by_dataset.csv"
        stage_summary_overall_path = aggregate_dir / "stage_summary_overall.csv"
        stage_summary_by_dataset.to_csv(stage_summary_by_dataset_path, index=False, encoding="utf-8-sig")
        stage_summary_overall.to_csv(stage_summary_overall_path, index=False, encoding="utf-8-sig")
        curve_stage_axis_max = int(getattr(args, "curve_stage_axis_max", fixed_stage))
        curve_paths = plot_curves(
            aggregate_dir,
            stage_history,
            classifier_name,
            max_stage=int(fixed_stage),
            stage_axis_max=curve_stage_axis_max,
            loss_axis_range=(0.0, 1.0),
            mcc_axis_range=(0.0, 1.0),
            smooth_curves=True,
            smooth_points=300,
        )
        stage_outputs = {
            "stage_history": str(stage_history_path),
            "stage_summary_by_dataset": str(stage_summary_by_dataset_path),
            "stage_summary_overall": str(stage_summary_overall_path),
            "training_curves": [str(path) for path in curve_paths],
            "curve_config": {
                "max_stage": int(fixed_stage),
                "stage_axis_max": int(curve_stage_axis_max),
                "loss_axis_range": [0.0, 1.0],
                "mcc_axis_range": [0.0, 1.0],
                "smooth_curves": True,
                "smooth_points": 300,
            },
        }

    manifest = {
        "classifier": classifier_name,
        "fixed_stage": int(fixed_stage),
        "fixed_stage_size": int(stage_size),
        "stage_artifact_mode": str(getattr(args, "stage_artifact_mode", "full")),
        "fixed_stage_training_mode": (
            "incremental_stage_trace"
            if bool(getattr(args, "save_stage_artifacts", False))
            else ("one_shot_total_rounds" if classifier_name == "xgboost" else "incremental_stage_replay")
        ),
        "validation_log": str(classifier_log_path),
        "fold_metrics": str(fold_metrics_path),
        "summary_metrics": str(summary_metrics_path),
        "ranking_summary": str(ranking_summary_path),
        "plots": plots,
        "stage_outputs": stage_outputs,
        "dataset_count": int(len(datasets)),
        "n_splits": int(args.n_splits),
    }
    write_json(classifier_dir / "manifest.json", manifest)
    log_event(
        f"completed classifier={classifier_name}: datasets={len(datasets)}, folds={len(fold_metrics)}",
        log_path,
    )
    log_event(
        f"completed classifier={classifier_name}: datasets={len(datasets)}, folds={len(fold_metrics)}",
        classifier_log_path,
    )
    return manifest


def run_fixed_stage_dataset_validation(
    staged_run_dir: Path,
    positive_input: Path,
    negative_dir: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    ensure_args(args)
    staged_manifest = load_staged_manifest(staged_run_dir)
    staged_config = load_reference_fold_config(staged_run_dir, staged_manifest, args.classifiers)
    runtime_args = apply_staged_config(args, staged_config)
    validate_optional_classifier_dependencies(runtime_args.classifiers)
    output_dir.mkdir(parents=True, exist_ok=True)

    log_path = output_dir / "validation_run.log"
    log_event(
        "loading fixed-stage dataset validation inputs: "
        f"staged_run_dir={staged_run_dir}, positive_input={positive_input}, negative_dir={negative_dir}, output_dir={output_dir}",
        log_path,
    )
    fixed_stages = fixed_stage_manifest(
        staged_run_dir,
        staged_manifest,
        list(runtime_args.classifiers),
        override_fixed_stage=getattr(runtime_args, "override_fixed_stage", None),
    )
    positive_frame, positive_columns = load_positive_frame(
        path=positive_input,
        cdr3b_column=runtime_args.positive_cdr3b_col,
        peptide_column=runtime_args.positive_peptide_col,
        hla_column=runtime_args.positive_hla_col,
        max_rows=runtime_args.max_rows_per_class,
        random_seed=runtime_args.random_seed,
    )
    datasets = discover_negative_datasets(negative_dir, runtime_args.datasets)
    if bool(getattr(runtime_args, "exclude_random_baseline", False)):
        datasets = [definition for definition in datasets if definition.name != "random"]
        if not datasets:
            raise ValueError("exclude_random_baseline removed every dataset; no validation datasets remain.")
    log_event(
        f"data loaded: classifiers={len(runtime_args.classifiers)}, datasets={len(datasets)}, positive_rows={len(positive_frame)}",
        log_path,
    )

    progress = FixedStageValidationProgress(
        total_steps=fixed_stage_total_steps(
            dataset_count=len(datasets),
            fixed_stages=fixed_stages,
            classifier_names=list(runtime_args.classifiers),
            n_splits=runtime_args.n_splits,
            save_stage_artifacts=bool(getattr(runtime_args, "save_stage_artifacts", False)),
        ),
        output_dir=output_dir,
        enabled=not bool(getattr(runtime_args, "no_progress", False)),
    )
    progress.write_status(completed=False)
    progress.render(completed=False)

    run_manifest = {
        "staged_run_dir": str(staged_run_dir),
        "positive_input": str(positive_input),
        "negative_dir": str(negative_dir),
        "output_dir": str(output_dir),
        "classifiers": list(runtime_args.classifiers),
        "feature_set": str(runtime_args.feature_set),
        "n_splits": int(runtime_args.n_splits),
        "random_seed": int(runtime_args.random_seed),
        "max_rows_per_class": runtime_args.max_rows_per_class,
        "save_plots": bool(getattr(runtime_args, "save_plots", False)),
        "save_stage_artifacts": bool(getattr(runtime_args, "save_stage_artifacts", False)),
        "exclude_random_baseline": bool(getattr(runtime_args, "exclude_random_baseline", False)),
        "override_fixed_stage": getattr(runtime_args, "override_fixed_stage", None),
        "curve_stage_axis_max": int(getattr(runtime_args, "curve_stage_axis_max", 10)),
        "show_progress": not bool(getattr(runtime_args, "no_progress", False)),
        "requested_n_jobs": int(args.n_jobs),
        "effective_n_jobs": int(runtime_args.n_jobs),
        "positive_columns": {
            "cdr3b": positive_columns.cdr3b,
            "peptide": positive_columns.peptide,
            "hla": positive_columns.hla,
        },
        "feature_config": {
            "feature_set": runtime_args.feature_set,
            "cdr3b_ngram": [runtime_args.cdr3b_ngram_min, runtime_args.cdr3b_ngram_max],
            "peptide_ngram": [runtime_args.peptide_ngram_min, runtime_args.peptide_ngram_max],
            "hla_ngram": [runtime_args.hla_ngram_min, runtime_args.hla_ngram_max],
            "min_df": int(runtime_args.min_df),
            "xgb_tree_method": str(runtime_args.xgb_tree_method),
            "xgb_device": str(runtime_args.xgb_device),
        },
        "staged_reference_config": {key: staged_config.get(key) for key in STAGED_CONFIG_KEYS if key in staged_config},
        "datasets": [dataset_manifest_row(definition) for definition in datasets],
        "fixed_stages": fixed_stages,
        "classifier_outputs": {},
        "progress_file": str(progress.status_path),
        "validation_log": str(log_path),
    }

    for classifier_index, classifier_name in enumerate(runtime_args.classifiers, start=1):
        run_manifest["classifier_outputs"][classifier_name] = run_classifier_validation(
            classifier_name=classifier_name,
            fixed_stage=int(fixed_stages[classifier_name]["best_stage"]),
            positive_frame=positive_frame,
            datasets=datasets,
            args=runtime_args,
            output_dir=output_dir,
            progress=progress,
            classifier_index=classifier_index,
            classifier_total=len(runtime_args.classifiers),
            log_path=log_path,
        )

    write_json(output_dir / "manifest.json", run_manifest)
    progress.finish()
    log_event("fixed-stage dataset validation completed", log_path)
    return run_manifest


def main(program_start_logged: bool = False) -> None:
    """Execute the fixed-stage validation workflow."""
    if not program_start_logged:
        log_event("program start: rn_screener.fixed_stage_dataset_validation")
    args = parse_args()
    output_dir = resolve_output_dir(args.output_dir)
    manifest = run_fixed_stage_dataset_validation(
        staged_run_dir=args.staged_run_dir,
        positive_input=args.positive_input,
        negative_dir=args.negative_dir,
        output_dir=output_dir,
        args=args,
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
