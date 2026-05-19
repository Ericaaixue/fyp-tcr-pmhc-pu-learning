"""Continue staged training for tree-based validation models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from rn_screener.staged_validation import (
    RunLogger,
    StageProgress,
    aggregate_stage_history,
    build_feature_transformer,
    compute_metrics,
    fit_model_to_stage,
    iso_now,
    plot_curves,
    predicted_scores,
    save_stage_checkpoint,
    select_best_stage,
    stage_size_for_model,
    summarize_fold_results,
    train_one_stage,
    write_json,
)
from rn_screener.validation import (
    DatasetDefinition,
    discover_negative_datasets,
    load_negative_frame,
    load_positive_frame,
    resolve_runtime_n_jobs,
    validate_optional_classifier_dependencies,
)


SUPPORTED_CLASSIFIERS = ["random_forest", "xgboost"]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for staged continuation runs."""
    parser = argparse.ArgumentParser(
        description=(
            "Continue staged training for random_forest/xgboost from an existing staged "
            "validation run and stop automatically when overfitting signals appear."
        )
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--classifiers", nargs="+", default=list(SUPPORTED_CLASSIFIERS), choices=SUPPORTED_CLASSIFIERS)
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--max-total-stages", type=int, default=30)
    parser.add_argument("--overfit-patience", type=int, default=2)
    parser.add_argument("--train-mcc-min-delta", type=float, default=0.0005)
    parser.add_argument("--val-mcc-min-delta", type=float, default=0.0005)
    parser.add_argument(
        "--plot-max-stage",
        type=int,
        default=None,
        help="Optional upper stage bound used only when regenerating training-curve plots.",
    )
    parser.add_argument(
        "--refresh-plots-only",
        action="store_true",
        help="Skip continuation training and regenerate aggregate outputs from existing history files only.",
    )
    parser.add_argument("--save-plots", action="store_true")
    return parser.parse_args()


def ensure_args(args: argparse.Namespace) -> None:
    """Validate continuation-specific numeric arguments."""
    if args.max_total_stages <= 1:
        raise ValueError("max_total_stages must be greater than 1.")
    if args.overfit_patience <= 0:
        raise ValueError("overfit_patience must be positive.")
    if args.train_mcc_min_delta < 0 or args.val_mcc_min_delta < 0:
        raise ValueError("delta values must be non-negative.")
    if args.plot_max_stage is not None and args.plot_max_stage <= 0:
        raise ValueError("plot_max_stage must be positive when provided.")


def load_run_manifest(run_dir: Path) -> dict[str, Any]:
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Run manifest not found: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def namespace_from_config(config: dict[str, Any]) -> argparse.Namespace:
    payload = dict(config)
    for path_key in ["positive_input", "negative_dir", "output_dir"]:
        if path_key in payload and payload[path_key] is not None:
            payload[path_key] = Path(payload[path_key])
    return argparse.Namespace(**payload)


def resolve_definition(definitions: list[DatasetDefinition], name: str) -> DatasetDefinition:
    for definition in definitions:
        if definition.name == name:
            return definition
    raise ValueError(f"Dataset {name} is not available in the saved run.")


def target_dataset_names_for_model(model_dir: Path, requested: list[str] | None, manifest_datasets: list[str] | None) -> list[str]:
    if requested:
        return list(requested)
    if manifest_datasets:
        return list(manifest_datasets)
    dataset_dirs = sorted(path.name for path in (model_dir / "datasets").glob("*") if path.is_dir())
    return dataset_dirs


def load_split_indices(split_path: Path) -> dict[str, np.ndarray]:
    split_df = pd.read_csv(split_path, encoding="utf-8-sig")
    return {
        "outer_train": split_df.loc[split_df["outer_role"].astype(str) == "train", "row_index"].to_numpy(dtype=int),
        "outer_test": split_df.loc[split_df["outer_role"].astype(str) == "test", "row_index"].to_numpy(dtype=int),
        "inner_train": split_df.loc[
            (split_df["outer_role"].astype(str) == "train") & (split_df["inner_role"].astype(str) == "train"),
            "row_index",
        ].to_numpy(dtype=int),
        "inner_val": split_df.loc[
            (split_df["outer_role"].astype(str) == "train") & (split_df["inner_role"].astype(str) == "val"),
            "row_index",
        ].to_numpy(dtype=int),
    }


def load_existing_history(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame = frame.sort_values("stage").reset_index(drop=True)
    if "is_best" not in frame.columns:
        frame["is_best"] = 0
    return frame


def continuation_required(model_dir: Path, dataset_names: list[str], max_total_stages: int) -> bool:
    for dataset_name in dataset_names:
        dataset_dir = model_dir / "datasets" / dataset_name
        if not dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
        for history_path in sorted(dataset_dir.glob("fold_*/logs/history.csv")):
            history = load_existing_history(history_path)
            if int(history["stage"].max()) < max_total_stages:
                return True
    return False


def current_best_index(history: pd.DataFrame) -> int:
    rows = history.to_dict("records")
    selection = select_best_stage(rows)
    selected_stage = int(selection["selected_stage"])
    matches = history.index[history["stage"].astype(int) == selected_stage].tolist()
    if not matches:
        raise RuntimeError("Could not locate selected stage in history.")
    return int(matches[0])


def overfit_signal(
    previous_row: pd.Series,
    current_row: pd.Series,
    best_val_mcc_so_far: float,
    train_delta: float,
    val_delta: float,
) -> bool:
    train_up = float(current_row["train_mcc"]) > float(previous_row["train_mcc"]) + train_delta
    val_down_prev = float(current_row["val_mcc"]) < float(previous_row["val_mcc"]) - val_delta
    val_below_best = float(current_row["val_mcc"]) < float(best_val_mcc_so_far) - val_delta
    return bool(train_up and val_down_prev and val_below_best)


def dataset_frame(
    positive_frame: pd.DataFrame,
    definition: DatasetDefinition,
    config: argparse.Namespace,
) -> pd.DataFrame:
    negative_frame, _ = load_negative_frame(
        definition=definition,
        cdr3b_column=config.negative_cdr3b_col,
        peptide_column=config.negative_peptide_col,
        hla_column=config.negative_hla_col,
        max_rows=config.max_rows_per_class,
        random_seed=config.random_seed,
    )
    return pd.concat([positive_frame, negative_frame], ignore_index=True)


def build_predictions(frame: pd.DataFrame, y_true: np.ndarray, y_prob: np.ndarray) -> pd.DataFrame:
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


def maybe_refit_outer_model(
    classifier_name: str,
    config: argparse.Namespace,
    fold_dir: Path,
    data: pd.DataFrame,
    split_indices: dict[str, np.ndarray],
    seed: int,
    selected_stage: int,
    previous_selected_stage: int | None,
) -> dict[str, Any]:
    eval_dir = fold_dir / "eval"
    checkpoints_dir = fold_dir / "checkpoints"
    if previous_selected_stage == selected_stage and (eval_dir / "test_metrics.json").exists():
        return json.loads((eval_dir / "test_metrics.json").read_text(encoding="utf-8"))

    outer_train_index = split_indices["outer_train"]
    outer_test_index = split_indices["outer_test"]
    x_outer_train = data.iloc[outer_train_index][["CDR3b", "Peptide", "HLA"]].reset_index(drop=True)
    y_outer_train = data.iloc[outer_train_index]["label"].to_numpy(dtype=np.int8)
    x_outer_test = data.iloc[outer_test_index][["CDR3b", "Peptide", "HLA"]].reset_index(drop=True)
    y_outer_test = data.iloc[outer_test_index]["label"].to_numpy(dtype=np.int8)

    transformer = build_feature_transformer(config)
    x_outer_train_matrix = transformer.fit_transform(x_outer_train)
    x_outer_test_matrix = transformer.transform(x_outer_test)
    joblib.dump(transformer, checkpoints_dir / "outer_feature_transformer.joblib", compress=3)

    estimator = fit_model_to_stage(classifier_name, x_outer_train_matrix, y_outer_train, config, seed, selected_stage)
    stage_size = stage_size_for_model(classifier_name, selected_stage, config)
    save_stage_checkpoint(
        checkpoints_dir / "final_outer_train_best_stage.joblib",
        estimator,
        classifier_name,
        selected_stage,
        seed,
        stage_size,
    )

    train_prob = predicted_scores(estimator, x_outer_train_matrix)
    test_prob = predicted_scores(estimator, x_outer_test_matrix)
    train_metrics = compute_metrics(y_outer_train, train_prob)
    test_metrics = compute_metrics(y_outer_test, test_prob)

    write_json(
        eval_dir / "final_outer_train_metrics.json",
        {
            **train_metrics,
            "best_stage": int(selected_stage),
            "stage_size": int(stage_size),
            "n_train": int(len(y_outer_train)),
        },
    )
    write_json(
        eval_dir / "test_metrics.json",
        {
            **test_metrics,
            "best_stage": int(selected_stage),
            "stage_size": int(stage_size),
            "n_test": int(len(y_outer_test)),
            "n_test_pos": int(np.sum(y_outer_test == 1)),
            "n_test_neg": int(np.sum(y_outer_test == 0)),
        },
    )
    build_predictions(data.iloc[outer_test_index].reset_index(drop=True), y_outer_test, test_prob).to_csv(
        eval_dir / "test_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return {
        **test_metrics,
        "best_stage": int(selected_stage),
        "stage_size": int(stage_size),
    }


def refresh_model_outputs(
    model_dir: Path,
    classifier_name: str,
    save_plots: bool,
    plot_max_stage: int | None = None,
    stage_axis_max: int | None = None,
    loss_axis_range: tuple[float, float] | None = None,
    mcc_axis_range: tuple[float, float] | None = None,
    add_stage_zero_anchor: bool = False,
    smooth_curves: bool = False,
    smooth_points: int = 300,
) -> dict[str, Any]:
    aggregate_dir = model_dir / "aggregate"
    history_frames: list[pd.DataFrame] = []
    fold_rows: list[dict[str, Any]] = []

    for history_path in sorted(model_dir.glob("datasets/*/fold_*/logs/history.csv")):
        fold_dir = history_path.parents[1]
        metadata_dir = fold_dir / "metadata"
        eval_dir = fold_dir / "eval"
        history = pd.read_csv(history_path, encoding="utf-8-sig")
        history_frames.append(history)
        best_stage_payload = json.loads((metadata_dir / "best_stage.json").read_text(encoding="utf-8"))
        test_payload = json.loads((eval_dir / "test_metrics.json").read_text(encoding="utf-8"))
        selected_stage = int(best_stage_payload["selected_stage"])
        selected_stage_rows = history.loc[history["stage"].astype(int) == selected_stage]
        if selected_stage_rows.empty:
            raise RuntimeError(
                f"Could not locate selected_stage={selected_stage} in history file {history_path}."
            )
        selected_stage_size = int(selected_stage_rows["stage_size"].iloc[0])
        fold_rows.append(
            {
                "dataset_name": str(history["dataset_name"].iloc[0]),
                "pu_method": str(history["pu_method"].iloc[0]),
                "sampling_strategy": str(history["sampling_strategy"].iloc[0]),
                "classifier": classifier_name,
                "feature_set": str(history["feature_set"].iloc[0]),
                "fold_id": int(history["fold_id"].iloc[0]),
                "seed": int(history["seed"].iloc[0]),
                "best_stage": selected_stage,
                "best_stage_size": selected_stage_size,
                "best_val_mcc": float(best_stage_payload["best_val_mcc"]),
                "test_loss": float(test_payload["loss"]),
                "test_mcc": float(test_payload["mcc"]),
                "test_pr_auc": float(test_payload["pr_auc"]),
                "test_roc_auc": float(test_payload["roc_auc"]),
                "test_bal_acc": float(test_payload["bal_acc"]),
                "test_precision": float(test_payload["precision"]),
                "test_recall": float(test_payload["recall"]),
                "test_specificity": float(test_payload["specificity"]),
                "test_f1": float(test_payload["f1"]),
                "test_brier_score": float(test_payload["brier_score"]),
                "n_outer_train": int(json.loads((eval_dir / "final_outer_train_metrics.json").read_text(encoding="utf-8"))["n_train"]),
                "n_outer_test": int(test_payload["n_test"]),
            }
        )

    if not history_frames:
        raise RuntimeError(f"No fold history files found under {model_dir}.")

    stage_history = pd.concat(history_frames, ignore_index=True)
    fold_summary = pd.DataFrame(fold_rows).sort_values(["dataset_name", "fold_id"]).reset_index(drop=True)
    stage_history.to_csv(aggregate_dir / "stage_history.csv", index=False, encoding="utf-8-sig")
    fold_summary.to_csv(aggregate_dir / "fold_summary.csv", index=False, encoding="utf-8-sig")

    by_dataset, overall = aggregate_stage_history(stage_history)
    by_dataset.to_csv(aggregate_dir / "stage_summary_by_dataset.csv", index=False, encoding="utf-8-sig")
    overall.to_csv(aggregate_dir / "stage_summary_overall.csv", index=False, encoding="utf-8-sig")

    final_summary = summarize_fold_results(fold_summary)
    final_summary.to_csv(aggregate_dir / "final_test_summary.csv", index=False, encoding="utf-8-sig")

    plot_paths: list[str] = []
    if save_plots:
        plot_paths = [
            str(path)
            for path in plot_curves(
                aggregate_dir,
                stage_history,
                classifier_name,
                max_stage=plot_max_stage,
                stage_axis_max=stage_axis_max,
                loss_axis_range=loss_axis_range,
                mcc_axis_range=mcc_axis_range,
                add_stage_zero_anchor=add_stage_zero_anchor,
                smooth_curves=smooth_curves,
                smooth_points=smooth_points,
            )
        ]

    manifest = json.loads((model_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["stage_history"] = str(aggregate_dir / "stage_history.csv")
    manifest["fold_summary"] = str(aggregate_dir / "fold_summary.csv")
    manifest["stage_summary_by_dataset"] = str(aggregate_dir / "stage_summary_by_dataset.csv")
    manifest["stage_summary_overall"] = str(aggregate_dir / "stage_summary_overall.csv")
    manifest["final_test_summary"] = str(aggregate_dir / "final_test_summary.csv")
    manifest["plots"] = plot_paths
    manifest["plot_max_stage"] = None if plot_max_stage is None else int(plot_max_stage)
    manifest["stage_axis_max"] = None if stage_axis_max is None else int(stage_axis_max)
    manifest["loss_axis_range"] = None if loss_axis_range is None else [float(loss_axis_range[0]), float(loss_axis_range[1])]
    manifest["mcc_axis_range"] = None if mcc_axis_range is None else [float(mcc_axis_range[0]), float(mcc_axis_range[1])]
    manifest["add_stage_zero_anchor"] = bool(add_stage_zero_anchor)
    manifest["smooth_curves"] = bool(smooth_curves)
    manifest["smooth_points"] = int(smooth_points)
    manifest["updated_at"] = iso_now()
    write_json(model_dir / "manifest.json", manifest)
    return manifest


def continue_fold(
    classifier_name: str,
    config: argparse.Namespace,
    definition: DatasetDefinition,
    data: pd.DataFrame,
    fold_dir: Path,
    logger: RunLogger,
    progress: StageProgress,
    train_delta: float,
    val_delta: float,
    patience: int,
    max_total_stages: int,
) -> None:
    split_indices = load_split_indices(fold_dir / "split" / "split_ids.csv")
    history_path = fold_dir / "logs" / "history.csv"
    history = load_existing_history(history_path)
    current_stage = int(history["stage"].max())
    if current_stage >= max_total_stages:
        logger.log(
            f"skip continuation: classifier={classifier_name} dataset={definition.name} fold={fold_dir.name} "
            f"current_stage={current_stage} already reaches max_total_stages={max_total_stages}"
        )
        return

    checkpoints_dir = fold_dir / "checkpoints"
    metadata_dir = fold_dir / "metadata"
    eval_dir = fold_dir / "eval"
    split_name = fold_dir.name
    fold_id = int(split_name.split("_")[-1])
    seed = int(history["seed"].iloc[0])

    estimator_payload = joblib.load(checkpoints_dir / f"stage_{current_stage:02d}.joblib")
    estimator = estimator_payload["estimator"]
    transformer = joblib.load(checkpoints_dir / "inner_feature_transformer.joblib")

    x_inner_train = data.iloc[split_indices["inner_train"]][["CDR3b", "Peptide", "HLA"]].reset_index(drop=True)
    y_inner_train = data.iloc[split_indices["inner_train"]]["label"].to_numpy(dtype=np.int8)
    x_inner_val = data.iloc[split_indices["inner_val"]][["CDR3b", "Peptide", "HLA"]].reset_index(drop=True)
    y_inner_val = data.iloc[split_indices["inner_val"]]["label"].to_numpy(dtype=np.int8)
    x_inner_train_matrix = transformer.transform(x_inner_train)
    x_inner_val_matrix = transformer.transform(x_inner_val)

    best_idx = current_best_index(history)
    best_val_mcc = float(history.loc[best_idx, "val_mcc"])
    previous_selected_stage = None
    best_stage_path = metadata_dir / "best_stage.json"
    if best_stage_path.exists():
        previous_selected_stage = int(json.loads(best_stage_path.read_text(encoding="utf-8"))["selected_stage"])

    overfit_streak = 0
    stop_reason = "max_total_stages_reached"
    stop_stage = current_stage

    for stage_id in range(current_stage + 1, max_total_stages + 1):
        progress.begin(definition.name, fold_id, stage_id, "continuation_inner_train")
        estimator = train_one_stage(classifier_name, estimator, x_inner_train_matrix, y_inner_train, config, seed)
        train_prob = predicted_scores(estimator, x_inner_train_matrix)
        val_prob = predicted_scores(estimator, x_inner_val_matrix)
        train_metrics = compute_metrics(y_inner_train, train_prob)
        val_metrics = compute_metrics(y_inner_val, val_prob)
        stage_size = stage_size_for_model(classifier_name, stage_id, config)

        stage_row = {
            "dataset_name": definition.name,
            "pu_method": definition.source_method,
            "sampling_strategy": definition.strategy,
            "classifier": classifier_name,
            "feature_set": config.feature_set,
            "fold_id": int(fold_id),
            "stage": int(stage_id),
            "stage_size": int(stage_size),
            "seed": int(seed),
            "train_rows": int(len(y_inner_train)),
            "val_rows": int(len(y_inner_val)),
            "epoch_time_sec": float("nan"),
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
        previous_row = history.iloc[-1]
        history = pd.concat([history, pd.DataFrame([stage_row])], ignore_index=True)
        new_idx = len(history) - 1

        if float(stage_row["val_mcc"]) > best_val_mcc:
            history.loc[history["is_best"] == 1, "is_best"] = 0
            history.loc[new_idx, "is_best"] = 1
            best_val_mcc = float(stage_row["val_mcc"])
            best_idx = new_idx
            save_stage_checkpoint(
                checkpoints_dir / "best_inner_stage.joblib",
                estimator,
                classifier_name,
                stage_id,
                seed,
                stage_size,
            )
        if overfit_signal(previous_row, history.iloc[new_idx], best_val_mcc, train_delta, val_delta):
            overfit_streak += 1
        else:
            overfit_streak = 0

        save_stage_checkpoint(
            checkpoints_dir / f"stage_{stage_id:02d}.joblib",
            estimator,
            classifier_name,
            stage_id,
            seed,
            stage_size,
        )
        history.to_csv(history_path, index=False, encoding="utf-8-sig")
        progress.advance(definition.name, fold_id, stage_id, "continuation_inner_train")
        logger.log(
            f"continuation classifier={classifier_name} dataset={definition.name} fold={fold_id} "
            f"stage={stage_id}/{max_total_stages} train_mcc={stage_row['train_mcc']:.4f} "
            f"val_mcc={stage_row['val_mcc']:.4f} overfit_streak={overfit_streak}"
        )

        stop_stage = stage_id
        if overfit_streak >= patience:
            stop_reason = "overfit_signal"
            break

    selected_stage = int(history.loc[best_idx, "stage"])
    selected_stage_size = int(history.loc[best_idx, "stage_size"])
    best_val_predictions = build_predictions(
        data.iloc[split_indices["inner_val"]].reset_index(drop=True),
        y_inner_val,
        predicted_scores(joblib.load(checkpoints_dir / f"stage_{selected_stage:02d}.joblib")["estimator"], x_inner_val_matrix),
    )
    best_val_predictions.to_csv(eval_dir / "best_val_predictions.csv", index=False, encoding="utf-8-sig")
    write_json(
        eval_dir / "best_stage_val_metrics.json",
        {
            **compute_metrics(
                y_inner_val,
                predicted_scores(joblib.load(checkpoints_dir / f"stage_{selected_stage:02d}.joblib")["estimator"], x_inner_val_matrix),
            ),
            "stage": int(selected_stage),
            "stage_size": int(selected_stage_size),
            "fold_id": int(fold_id),
        },
    )

    test_metrics = maybe_refit_outer_model(
        classifier_name=classifier_name,
        config=config,
        fold_dir=fold_dir,
        data=data,
        split_indices=split_indices,
        seed=seed,
        selected_stage=selected_stage,
        previous_selected_stage=previous_selected_stage,
    )
    write_json(
        best_stage_path,
        {
            "selected_stage": int(selected_stage),
            "selection_metric": "val_mcc",
            "selection_rule": "highest val_mcc, tie-breaker prefers earlier stage",
            "best_val_mcc": float(history.loc[best_idx, "val_mcc"]),
            "best_val_loss": float(history.loc[best_idx, "val_loss"]),
            "stage_size": int(selected_stage_size),
            "classifier": classifier_name,
            "dataset_name": definition.name,
            "feature_set": config.feature_set,
            "fold_id": int(fold_id),
            "stop_reason": stop_reason,
            "stop_stage": int(stop_stage),
            "overfit_patience": int(patience),
            "train_mcc_min_delta": float(train_delta),
            "val_mcc_min_delta": float(val_delta),
            "updated_at": iso_now(),
            "test_mcc": float(test_metrics["mcc"]),
        },
    )
    write_json(
        metadata_dir / "run_status.json",
        {
            "completed": True,
            "updated_at": iso_now(),
            "classifier": classifier_name,
            "dataset_name": definition.name,
            "fold_id": int(fold_id),
            "selected_stage": int(selected_stage),
            "current_stage_evaluated": int(history["stage"].max()),
            "stop_reason": stop_reason,
        },
    )


def continue_model(
    classifier_name: str,
    run_dir: Path,
    top_manifest: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    model_dir = run_dir / classifier_name
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    logger = RunLogger(model_dir / "training_progress.log")
    progress = StageProgress(
        total_steps=max(1, len(list((model_dir / "datasets").glob("*/fold_*"))) * max(1, args.max_total_stages)),
        output_path=model_dir / "continuation_progress.json",
        logger=logger,
        model_name=classifier_name,
    )
    progress.write(completed=False)

    config_path = next(model_dir.glob("datasets/*/fold_*/metadata/fold_config.json"), None)
    if config_path is None:
        raise FileNotFoundError(f"No fold_config.json files found under {model_dir}.")
    config = namespace_from_config(json.loads(config_path.read_text(encoding="utf-8")))
    config.n_jobs = resolve_runtime_n_jobs(int(config.n_jobs), bool(getattr(config, "allow_windows_parallel", False)))

    if args.refresh_plots_only:
        logger.log(
            f"refresh-plots-only for classifier={classifier_name}: skipping continuation training and "
            "rebuilding aggregate outputs from existing fold history."
        )
        manifest = refresh_model_outputs(
            model_dir,
            classifier_name,
            save_plots=args.save_plots or bool(config.save_plots),
            plot_max_stage=args.plot_max_stage,
        )
        progress.finish()
        return manifest

    target_dataset_names = target_dataset_names_for_model(model_dir, args.datasets, top_manifest.get("datasets"))
    if not target_dataset_names:
        raise RuntimeError(f"No target datasets found under {model_dir}.")
    if not continuation_required(model_dir, target_dataset_names, args.max_total_stages):
        logger.log(
            f"skip continuation for classifier={classifier_name}: all requested folds already reach "
            f"max_total_stages={args.max_total_stages}; refreshing aggregate outputs only."
        )
        manifest = refresh_model_outputs(
            model_dir,
            classifier_name,
            save_plots=args.save_plots or bool(config.save_plots),
            plot_max_stage=args.plot_max_stage,
        )
        progress.finish()
        return manifest

    positive_frame, _ = load_positive_frame(
        path=Path(top_manifest["positive_input"]),
        cdr3b_column=config.positive_cdr3b_col,
        peptide_column=config.positive_peptide_col,
        hla_column=config.positive_hla_col,
        max_rows=config.max_rows_per_class,
        random_seed=config.random_seed,
    )
    definitions = discover_negative_datasets(Path(top_manifest["negative_dir"]), target_dataset_names)

    for dataset_name in target_dataset_names:
        definition = resolve_definition(definitions, dataset_name)
        data = dataset_frame(positive_frame, definition, config)
        dataset_dir = model_dir / "datasets" / dataset_name
        if not dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found for {classifier_name}: {dataset_dir}")
        for fold_dir in sorted(dataset_dir.glob("fold_*")):
            continue_fold(
                classifier_name=classifier_name,
                config=config,
                definition=definition,
                data=data,
                fold_dir=fold_dir,
                logger=logger,
                progress=progress,
                train_delta=args.train_mcc_min_delta,
                val_delta=args.val_mcc_min_delta,
                patience=args.overfit_patience,
                max_total_stages=args.max_total_stages,
            )

    manifest = refresh_model_outputs(
        model_dir,
        classifier_name,
        save_plots=args.save_plots or bool(config.save_plots),
        plot_max_stage=args.plot_max_stage,
    )
    progress.finish()
    return manifest


def run_continuation(args: argparse.Namespace) -> dict[str, Any]:
    ensure_args(args)
    top_manifest = load_run_manifest(args.run_dir)
    validate_optional_classifier_dependencies(args.classifiers)
    result = {
        "run_dir": str(args.run_dir),
        "classifiers": list(args.classifiers),
        "max_total_stages": int(args.max_total_stages),
        "overfit_patience": int(args.overfit_patience),
        "train_mcc_min_delta": float(args.train_mcc_min_delta),
        "val_mcc_min_delta": float(args.val_mcc_min_delta),
        "plot_max_stage": None if args.plot_max_stage is None else int(args.plot_max_stage),
        "refresh_plots_only": bool(args.refresh_plots_only),
        "updated_models": {},
    }
    for classifier_name in args.classifiers:
        result["updated_models"][classifier_name] = continue_model(classifier_name, args.run_dir, top_manifest, args)
    write_json(args.run_dir / f"continuation_manifest_{iso_now().replace(':', '').replace('-', '')}.json", result)
    refreshed_top_manifest = json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
    refreshed_top_manifest["continuation"] = {
        "updated_at": iso_now(),
        "classifiers": list(args.classifiers),
        "max_total_stages": int(args.max_total_stages),
        "overfit_patience": int(args.overfit_patience),
        "plot_max_stage": None if args.plot_max_stage is None else int(args.plot_max_stage),
        "refresh_plots_only": bool(args.refresh_plots_only),
    }
    write_json(args.run_dir / "manifest.json", refreshed_top_manifest)
    return result


def main(program_start_logged: bool = False) -> None:
    """Execute the staged continuation workflow."""
    if not program_start_logged:
        print(f"[{iso_now()}] program start: rn_screener.staged_continue", flush=True)
    args = parse_args()
    result = run_continuation(args)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
