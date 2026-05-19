"""Summarize stage-history artifacts across validation models."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import pandas as pd

from rn_screener.staged_validation import write_json


SUPPORTED_CLASSIFIERS = ["logistic", "complement_nb", "random_forest", "xgboost"]
DEFAULT_CLASSIFIERS = ["logistic", "complement_nb", "random_forest"]


def iso_now() -> str:
    """Return an ISO timestamp with second-level precision."""
    return datetime.now().isoformat(timespec="seconds")


def log_event(message: str) -> None:
    """Print one timestamped progress message."""
    print(f"[{iso_now()}] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for stage-history summarization."""
    parser = argparse.ArgumentParser(
        description=(
            "Load per-model aggregate/stage_history.csv files from a fixed-stage validation "
            "run and summarize loss, MCC, gap, and overfitting indicators across datasets and stages."
        )
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--classifiers",
        nargs="+",
        default=list(DEFAULT_CLASSIFIERS),
        choices=SUPPORTED_CLASSIFIERS,
        help=(
            "Classifier histories to summarize. Defaults to logistic, "
            "complement_nb, and random_forest; xgboost remains available "
            "when requested explicitly."
        ),
    )
    parser.add_argument(
        "--include-stage-zero",
        action="store_true",
        help="Keep stage 0 rows in the exported summaries. By default, summaries start at stage 1.",
    )
    return parser.parse_args()


def ensure_args(args: argparse.Namespace) -> None:
    if not args.run_dir.exists():
        raise FileNotFoundError(f"Run directory does not exist: {args.run_dir}")


def resolve_output_dir(run_dir: Path, output_dir: Path | None) -> Path:
    if output_dir is not None:
        return output_dir
    return run_dir / "stage_history_analysis"


def load_manifest(run_dir: Path) -> dict[str, Any] | None:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        return None
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def stage_history_path_from_manifest(run_dir: Path, manifest: dict[str, Any] | None, classifier_name: str) -> Path | None:
    if manifest is None:
        return None
    classifier_payload = manifest.get("classifier_outputs", {}).get(classifier_name)
    if classifier_payload is None:
        classifier_payload = manifest.get("model_outputs", {}).get(classifier_name)
    if classifier_payload is None:
        return None
    stage_outputs = classifier_payload.get("stage_outputs", {})
    raw_path = stage_outputs.get("stage_history") or classifier_payload.get("stage_history")
    if raw_path is None:
        return None
    path = Path(str(raw_path))
    return path if path.is_absolute() else (run_dir / path)


def discover_stage_history_paths(run_dir: Path, classifier_names: list[str]) -> dict[str, Path]:
    manifest = load_manifest(run_dir)
    rows: dict[str, Path] = {}
    for classifier_name in classifier_names:
        path = stage_history_path_from_manifest(run_dir, manifest, classifier_name)
        if path is None:
            candidate = run_dir / classifier_name / "aggregate" / "stage_history.csv"
            path = candidate if candidate.exists() else None
        if path is None or not path.exists():
            raise FileNotFoundError(
                f"Could not find aggregate/stage_history.csv for classifier '{classifier_name}' under {run_dir}."
            )
        rows[classifier_name] = path
    return rows


def load_stage_history_frames(run_dir: Path, classifier_names: list[str], include_stage_zero: bool) -> tuple[pd.DataFrame, dict[str, str]]:
    paths = discover_stage_history_paths(run_dir, classifier_names)
    frames: list[pd.DataFrame] = []
    manifest_rows: dict[str, str] = {}
    for classifier_name, path in paths.items():
        frame = pd.read_csv(path, encoding="utf-8-sig")
        if frame.empty:
            raise ValueError(f"Stage history is empty for classifier '{classifier_name}': {path}")
        frame["classifier"] = classifier_name
        frame["stage"] = pd.to_numeric(frame["stage"], errors="coerce")
        frame = frame.dropna(subset=["stage"]).copy()
        frame["stage"] = frame["stage"].astype(int)
        if not include_stage_zero:
            frame = frame.loc[frame["stage"] > 0].copy()
        if frame.empty:
            raise ValueError(f"No usable stage rows remain for classifier '{classifier_name}' after filtering.")
        frames.append(frame)
        manifest_rows[classifier_name] = str(path)
    combined = pd.concat(frames, ignore_index=True)
    combined["loss_gap_val_minus_train"] = combined["val_loss"].astype(float) - combined["train_loss"].astype(float)
    combined["mcc_gap_train_minus_val"] = combined["train_mcc"].astype(float) - combined["val_mcc"].astype(float)
    combined["abs_loss_gap"] = combined["loss_gap_val_minus_train"].abs()
    combined["abs_mcc_gap"] = combined["mcc_gap_train_minus_val"].abs()
    combined = combined.sort_values(["classifier", "dataset_name", "fold_id", "stage"]).reset_index(drop=True)
    return combined, manifest_rows


def metric_summary(frame: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    metrics = [
        "train_loss",
        "val_loss",
        "loss_gap_val_minus_train",
        "abs_loss_gap",
        "train_mcc",
        "val_mcc",
        "mcc_gap_train_minus_val",
        "abs_mcc_gap",
        "train_accuracy",
        "val_accuracy",
        "train_pr_auc",
        "val_pr_auc",
        "train_roc_auc",
        "val_roc_auc",
    ]
    rows: list[dict[str, Any]] = []
    for key, group in frame.groupby(group_columns, dropna=False):
        row = dict(zip(group_columns, key if isinstance(key, tuple) else (key,)))
        row["fold_count"] = int(group["fold_id"].nunique())
        row["row_count"] = int(len(group))
        for metric in metrics:
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=0))
            row[f"{metric}_min"] = float(values.min())
            row[f"{metric}_max"] = float(values.max())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_columns).reset_index(drop=True)


def pairwise_difference_columns(frame: pd.DataFrame, classifiers: list[str], metric_prefix: str) -> pd.DataFrame:
    for left, right in combinations(classifiers, 2):
        left_col = f"{left}_{metric_prefix}"
        right_col = f"{right}_{metric_prefix}"
        if left_col in frame.columns and right_col in frame.columns:
            frame[f"{left}_minus_{right}_{metric_prefix}"] = frame[left_col] - frame[right_col]
            frame[f"{right}_minus_{left}_{metric_prefix}"] = frame[right_col] - frame[left_col]
    return frame


def cross_model_dataset_stage_summary(dataset_stage_model_summary: pd.DataFrame, classifiers: list[str]) -> pd.DataFrame:
    subset = dataset_stage_model_summary[
        ["dataset_name", "stage", "classifier", "val_loss_mean", "val_mcc_mean", "loss_gap_val_minus_train_mean", "mcc_gap_train_minus_val_mean"]
    ].copy()
    pivot = subset.pivot_table(
        index=["dataset_name", "stage"],
        columns="classifier",
        values=["val_loss_mean", "val_mcc_mean", "loss_gap_val_minus_train_mean", "mcc_gap_train_minus_val_mean"],
        aggfunc="first",
    )
    pivot = pivot.sort_index(axis=1)
    pivot.columns = [f"{classifier}_{metric}" for metric, classifier in pivot.columns]
    result = pivot.reset_index()
    result = pairwise_difference_columns(result, classifiers, "mcc_gap_train_minus_val_mean")
    result = pairwise_difference_columns(result, classifiers, "loss_gap_val_minus_train_mean")
    result = pairwise_difference_columns(result, classifiers, "val_mcc_mean")
    result = pairwise_difference_columns(result, classifiers, "val_loss_mean")
    return result.sort_values(["dataset_name", "stage"]).reset_index(drop=True)


def cross_model_overall_stage_summary(classifier_stage_summary: pd.DataFrame, classifiers: list[str]) -> pd.DataFrame:
    subset = classifier_stage_summary[
        ["classifier", "stage", "val_loss_mean", "val_mcc_mean", "loss_gap_val_minus_train_mean", "mcc_gap_train_minus_val_mean"]
    ].copy()
    pivot = subset.pivot_table(
        index="stage",
        columns="classifier",
        values=["val_loss_mean", "val_mcc_mean", "loss_gap_val_minus_train_mean", "mcc_gap_train_minus_val_mean"],
        aggfunc="first",
    )
    pivot = pivot.sort_index(axis=1)
    pivot.columns = [f"{classifier}_{metric}" for metric, classifier in pivot.columns]
    result = pivot.reset_index()
    result = pairwise_difference_columns(result, classifiers, "mcc_gap_train_minus_val_mean")
    result = pairwise_difference_columns(result, classifiers, "loss_gap_val_minus_train_mean")
    result = pairwise_difference_columns(result, classifiers, "val_mcc_mean")
    result = pairwise_difference_columns(result, classifiers, "val_loss_mean")
    return result.sort_values("stage").reset_index(drop=True)


def export_csv(frame: pd.DataFrame, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    return str(path)


def summarize_stage_histories(run_dir: Path, output_dir: Path, classifier_names: list[str], include_stage_zero: bool) -> dict[str, Any]:
    combined, source_paths = load_stage_history_frames(run_dir, classifier_names, include_stage_zero)

    combined_path = export_csv(combined, output_dir / "combined_stage_history.csv")
    dataset_stage_model_summary = metric_summary(combined, ["classifier", "dataset_name", "stage"])
    dataset_stage_model_summary_path = export_csv(
        dataset_stage_model_summary,
        output_dir / "dataset_stage_model_summary.csv",
    )
    classifier_stage_summary = metric_summary(combined, ["classifier", "stage"])
    classifier_stage_summary_path = export_csv(
        classifier_stage_summary,
        output_dir / "classifier_stage_summary.csv",
    )
    cross_model_dataset_stage = cross_model_dataset_stage_summary(dataset_stage_model_summary, classifier_names)
    cross_model_dataset_stage_path = export_csv(
        cross_model_dataset_stage,
        output_dir / "cross_model_dataset_stage_comparison.csv",
    )
    cross_model_overall_stage = cross_model_overall_stage_summary(classifier_stage_summary, classifier_names)
    cross_model_overall_stage_path = export_csv(
        cross_model_overall_stage,
        output_dir / "cross_model_stage_comparison.csv",
    )

    manifest = {
        "run_dir": str(run_dir),
        "output_dir": str(output_dir),
        "generated_at": iso_now(),
        "include_stage_zero": bool(include_stage_zero),
        "classifiers": list(classifier_names),
        "source_stage_histories": source_paths,
        "outputs": {
            "combined_stage_history": combined_path,
            "dataset_stage_model_summary": dataset_stage_model_summary_path,
            "classifier_stage_summary": classifier_stage_summary_path,
            "cross_model_dataset_stage_comparison": cross_model_dataset_stage_path,
            "cross_model_stage_comparison": cross_model_overall_stage_path,
        },
        "column_notes": {
            "loss_gap_val_minus_train": "val_loss - train_loss; larger positive values indicate worse validation loss relative to training loss.",
            "mcc_gap_train_minus_val": "train_mcc - val_mcc; larger positive values indicate stronger overfitting under MCC.",
        },
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def main() -> None:
    """Execute the stage-history summarization workflow."""
    log_event("program start: rn_screener.stage_history_summary")
    args = parse_args()
    ensure_args(args)
    output_dir = resolve_output_dir(args.run_dir, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = summarize_stage_histories(
        run_dir=args.run_dir,
        output_dir=output_dir,
        classifier_names=list(args.classifiers),
        include_stage_zero=bool(args.include_stage_zero),
    )
    log_event(f"stage-history summary completed: output_dir={manifest['output_dir']}")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
