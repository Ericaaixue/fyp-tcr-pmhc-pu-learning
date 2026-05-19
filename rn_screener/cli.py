"""Command-line execution layer for RN screening methods."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rn_screener.registry import create_screener
from rn_screener.utils import load_feature_matrix, load_metadata, write_json


DEFAULT_METHODS = [
    "spy",
    "rocchio",
    "knn",
    "biased_svm",
    "weighted_logistic",
    "upu",
    "nnpu",
]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for RN screening runs."""
    parser = argparse.ArgumentParser(description="Run reliable-negative screening methods on numeric P/U matrices.")
    parser.add_argument("--x-pos", type=Path, required=True)
    parser.add_argument("--x-unlabeled", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--metadata-chunksize", type=int, default=200_000)
    parser.add_argument(
        "--metadata-in-scores",
        action="store_true",
        help="Include metadata columns in full u_scores.csv. By default metadata is only added to reliable_negatives.csv.",
    )
    parser.add_argument("--method", choices=[*DEFAULT_METHODS, "all"], default="all")
    parser.add_argument("--output-dir", type=Path, default=Path("rn_outputs"))
    parser.add_argument("--ratio", type=float, default=0.05)
    parser.add_argument("--rn-count", type=int, default=None)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--spy-ratio", type=float, default=0.1)
    parser.add_argument("--spy-quantile", type=float, default=0.05)
    parser.add_argument("--rocchio-initial-ratio", type=float, default=0.1)
    parser.add_argument("--rocchio-metric", default="euclidean")
    parser.add_argument("--rocchio-no-refine", action="store_true", help="Use pure Rocchio distance without SVM refinement.")
    parser.add_argument("--svm-kernel", choices=["linear", "rbf", "poly", "sigmoid"], default="linear")
    parser.add_argument("--svm-c", type=float, default=1.0)
    parser.add_argument("--svm-gamma", default="scale")
    parser.add_argument("--knn-k", type=int, default=5)
    parser.add_argument("--knn-score-mode", choices=["nearest", "mean"], default="mean")
    parser.add_argument("--knn-metric", default="euclidean")
    parser.add_argument(
        "--knn-positive-sample-size",
        type=int,
        default=None,
        help="Optional positive reference sample size for scalable approximate kNN RN scoring.",
    )
    parser.add_argument("--positive-weight", type=float, default=1.0)
    parser.add_argument("--unlabeled-weight", type=float, default=0.2)
    parser.add_argument("--logistic-c", type=float, default=1.0)
    parser.add_argument("--positive-prior", type=float, default=0.05)
    parser.add_argument("--model-type", choices=["linear", "mlp"], default="mlp")
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--nnpu-beta", type=float, default=0.0)
    parser.add_argument("--nnpu-gamma", type=float, default=1.0)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    return parser.parse_args()


def method_kwargs(method: str, args: argparse.Namespace) -> dict[str, Any]:
    """Build method-specific keyword arguments from parsed CLI options."""
    shared = {"random_state": args.random_seed}
    if method == "spy":
        return {**shared, "spy_ratio": args.spy_ratio, "spy_quantile": args.spy_quantile}
    if method == "rocchio":
        return {
            **shared,
            "initial_rn_ratio": args.rocchio_initial_ratio,
            "metric": args.rocchio_metric,
            "refine_with_svm": not args.rocchio_no_refine,
            "svm_kernel": args.svm_kernel,
            "svm_c": args.svm_c,
            "svm_gamma": args.svm_gamma,
        }
    if method == "knn":
        return {
            **shared,
            "k": args.knn_k,
            "score_mode": args.knn_score_mode,
            "metric": args.knn_metric,
            "positive_sample_size": args.knn_positive_sample_size,
        }
    if method == "biased_svm":
        return {
            **shared,
            "kernel": args.svm_kernel,
            "c": args.svm_c,
            "gamma": args.svm_gamma,
            "positive_weight": args.positive_weight,
            "unlabeled_weight": args.unlabeled_weight,
        }
    if method == "weighted_logistic":
        return {
            **shared,
            "positive_weight": args.positive_weight,
            "unlabeled_weight": args.unlabeled_weight,
            "c": args.logistic_c,
        }
    if method in {"upu", "nnpu"}:
        return {
            **shared,
            "positive_prior": args.positive_prior,
            "model_type": args.model_type,
            "hidden_dim": args.hidden_dim,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "beta": args.nnpu_beta,
            "gamma": args.nnpu_gamma,
            "device": args.device,
        }
    raise ValueError(method)


def load_metadata_rows(path: Path, indices: np.ndarray, chunksize: int) -> pd.DataFrame:
    order = {int(index): position for position, index in enumerate(indices)}
    selected = set(order)
    frames: list[pd.DataFrame] = []
    offset = 0
    for chunk in pd.read_csv(path, chunksize=chunksize):
        positions = np.arange(offset, offset + len(chunk), dtype=np.int64)
        mask = np.fromiter((int(position) in selected for position in positions), dtype=bool, count=len(positions))
        if mask.any():
            rows = chunk.iloc[np.flatnonzero(mask)].copy()
            rows.insert(0, "__u_index", positions[mask])
            frames.append(rows)
        offset += len(chunk)
        if sum(len(frame) for frame in frames) == len(indices):
            break
    if not frames:
        raise ValueError(f"No metadata rows were found in {path}.")
    metadata = pd.concat(frames, ignore_index=True)
    metadata["__order"] = metadata["__u_index"].map(order)
    if metadata["__order"].isna().any() or len(metadata) != len(indices):
        raise ValueError("Could not recover all selected metadata rows.")
    metadata = metadata.sort_values("__order").drop(columns=["__order", "__u_index"]).reset_index(drop=True)
    return metadata


def run_one(
    method: str,
    x_pos: np.ndarray,
    x_unlabeled: np.ndarray,
    metadata_for_scores: pd.DataFrame | None,
    args: argparse.Namespace,
) -> dict[str, Any]:
    output_dir = args.output_dir / method
    output_dir.mkdir(parents=True, exist_ok=True)
    screener = create_screener(method, **method_kwargs(method, args))
    screener.fit(x_pos, x_unlabeled)

    scores = screener.scores_to_frame(metadata=metadata_for_scores)
    selection = screener.select_rn(ratio=args.ratio, n=args.rn_count, metadata=None)
    scores_path = output_dir / "u_scores.csv"
    rn_path = output_dir / "reliable_negatives.csv"
    summary_path = output_dir / "summary.json"
    scores.to_csv(scores_path, index=False, encoding="utf-8-sig")

    selected_scores = scores.iloc[selection.indices].reset_index(drop=True)
    if args.metadata is not None and not args.metadata_in_scores:
        selected_metadata = load_metadata_rows(args.metadata, selection.indices, args.metadata_chunksize)
        pd.concat([selected_metadata, selected_scores], axis=1).to_csv(rn_path, index=False, encoding="utf-8-sig")
    else:
        selected_scores.to_csv(rn_path, index=False, encoding="utf-8-sig")

    all_scores = scores["rn_score"].to_numpy(dtype=float)
    summary = {
        "method": method,
        "scores": str(scores_path),
        "reliable_negatives": str(rn_path),
        "selected_rows": int(len(selection.indices)),
        "selected_threshold": selection.threshold,
        "total_unlabeled_rows": int(len(all_scores)),
        "score_direction": "lower_score_is_more_reliable_negative",
        "confidence_direction": "higher_rn_confidence_is_more_reliable_negative",
        "confidence_definition": "rank-normalized within method: best RN score gets 1.0, worst gets 0.0",
        "score_summary": {
            "mean": float(np.mean(all_scores)),
            "min": float(np.min(all_scores)),
            "median": float(np.median(all_scores)),
            "max": float(np.max(all_scores)),
        },
        "params": screener.get_params(),
        "diagnostics": screener.diagnostics_,
    }
    write_json(summary_path, summary)
    return summary


def main() -> None:
    """Run one or more RN screening methods and write their outputs."""
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    x_pos = load_feature_matrix(args.x_pos)
    x_unlabeled = load_feature_matrix(args.x_unlabeled)
    metadata = load_metadata(args.metadata) if args.metadata is not None and args.metadata_in_scores else None
    methods = DEFAULT_METHODS if args.method == "all" else [args.method]

    summaries = []
    for method in methods:
        print(f"Running {method}...")
        summaries.append(run_one(method, x_pos, x_unlabeled, metadata, args))

    manifest = {
        "x_pos": str(args.x_pos),
        "x_unlabeled": str(args.x_unlabeled),
        "metadata": str(args.metadata) if args.metadata else None,
        "output_dir": str(args.output_dir),
        "methods": methods,
        "summaries": summaries,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
