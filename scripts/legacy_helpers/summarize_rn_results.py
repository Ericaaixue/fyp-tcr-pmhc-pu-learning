"""Summarize RN screening outputs with plots and cross-method comparison tables."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MethodResult:
    """Describe one discovered RN method output directory."""
    label: str
    method: str
    root: Path
    scores_path: Path
    rn_path: Path
    summary_path: Path | None


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for RN result summarization."""
    parser = argparse.ArgumentParser(description="Summarize and visualize RN screening outputs.")
    parser.add_argument("--rn-output-dir", type=Path, nargs="+", required=True)
    parser.add_argument("--analysis-dir", type=Path, default=Path("rn_analysis"))
    parser.add_argument("--metadata", type=Path, default=None, help="Optional full U metadata CSV for full-vs-RN category plots.")
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument("--hist-bins", type=int, default=100)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--plot-sample-size", type=int, default=100_000)
    parser.add_argument("--correlation-sample-size", type=int, default=200_000)
    parser.add_argument("--random-seed", type=int, default=42)
    return parser.parse_args()


def discover_results(roots: Iterable[Path]) -> list[MethodResult]:
    """Discover method result directories under one or more root folders."""
    found: list[MethodResult] = []
    for root in roots:
        if not root.exists():
            raise FileNotFoundError(root)
        if (root / "u_scores.csv").exists() and (root / "reliable_negatives.csv").exists():
            found.append(
                MethodResult(
                    label=root.name,
                    method=root.name,
                    root=root,
                    scores_path=root / "u_scores.csv",
                    rn_path=root / "reliable_negatives.csv",
                    summary_path=root / "summary.json" if (root / "summary.json").exists() else None,
                )
            )
            continue
        for child in sorted(path for path in root.iterdir() if path.is_dir()):
            if (child / "u_scores.csv").exists() and (child / "reliable_negatives.csv").exists():
                found.append(
                    MethodResult(
                        label=child.name,
                        method=child.name,
                        root=child,
                        scores_path=child / "u_scores.csv",
                        rn_path=child / "reliable_negatives.csv",
                        summary_path=child / "summary.json" if (child / "summary.json").exists() else None,
                    )
                )
    labels = [result.label for result in found]
    if len(labels) != len(set(labels)):
        found = [
            MethodResult(
                label=f"{result.root.parent.name}__{result.label}",
                method=result.method,
                root=result.root,
                scores_path=result.scores_path,
                rn_path=result.rn_path,
                summary_path=result.summary_path,
            )
            for result in found
        ]
    if not found:
        raise ValueError("No method output directories with u_scores.csv and reliable_negatives.csv were found.")
    return found


def read_summary(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def read_scores(path: Path) -> pd.DataFrame:
    columns = ["u_index", "rn_score", "rn_confidence", "rn_rank"]
    header = pd.read_csv(path, nrows=0)
    missing = [column for column in columns if column not in header.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    return pd.read_csv(path, usecols=columns)


def read_rn(path: Path) -> pd.DataFrame:
    rn = pd.read_csv(path)
    if "u_index" not in rn.columns:
        raise ValueError(f"{path} is missing required column: u_index")
    return rn


def save_figure(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_score_distribution(scores: pd.DataFrame, summary: dict, label: str, output_dir: Path, hist_bins: int) -> dict[str, str]:
    outputs = {}
    threshold = summary.get("selected_threshold")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(scores["rn_score"], bins=hist_bins, color="#3b82f6", alpha=0.82)
    if threshold is not None:
        ax.axvline(float(threshold), color="#dc2626", linestyle="--", linewidth=1.5, label="RN threshold")
        ax.legend(frameon=False)
    ax.set_title(f"{label}: raw RN score distribution")
    ax.set_xlabel("rn_score, lower is more RN-like")
    ax.set_ylabel("U sample count")
    ax.grid(axis="y", alpha=0.2)
    path = output_dir / f"{label}_score_distribution.png"
    save_figure(fig, path)
    outputs["score_distribution"] = str(path)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(scores["rn_confidence"], bins=hist_bins, color="#16a34a", alpha=0.82)
    ax.set_title(f"{label}: normalized RN confidence distribution")
    ax.set_xlabel("rn_confidence, higher is more RN-like")
    ax.set_ylabel("U sample count")
    ax.grid(axis="y", alpha=0.2)
    path = output_dir / f"{label}_confidence_distribution.png"
    save_figure(fig, path)
    outputs["confidence_distribution"] = str(path)
    return outputs


def plot_rn_vs_nonrn(scores: pd.DataFrame, rn_indices: set[int], label: str, output_dir: Path, sample_size: int, seed: int) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    selected = scores[scores["u_index"].isin(rn_indices)]
    remaining = scores[~scores["u_index"].isin(rn_indices)]

    if len(selected) > sample_size:
        selected = selected.iloc[rng.choice(len(selected), size=sample_size, replace=False)]
    if len(remaining) > sample_size:
        remaining = remaining.iloc[rng.choice(len(remaining), size=sample_size, replace=False)]

    outputs = {}
    for column, pretty in [("rn_score", "Raw RN score"), ("rn_confidence", "RN confidence")]:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.boxplot(
            [selected[column].to_numpy(), remaining[column].to_numpy()],
            labels=["Selected RN", "Remaining U"],
            showfliers=False,
            patch_artist=True,
            boxprops={"facecolor": "#dbeafe", "edgecolor": "#1f2937"},
            medianprops={"color": "#dc2626", "linewidth": 1.4},
        )
        ax.set_title(f"{label}: {pretty} in selected RN vs remaining U")
        ax.set_ylabel(column)
        ax.grid(axis="y", alpha=0.25)
        path = output_dir / f"{label}_rn_vs_nonrn_{column}.png"
        save_figure(fig, path)
        outputs[f"rn_vs_nonrn_{column}"] = str(path)
    return outputs


def plot_rn_category_counts(rn: pd.DataFrame, label: str, output_dir: Path, top_n: int) -> dict[str, str]:
    outputs = {}
    for column in ["peptide", "HLA"]:
        if column not in rn.columns:
            continue
        counts = rn[column].astype("string").fillna("missing").value_counts().head(top_n)
        fig, ax = plt.subplots(figsize=(12, max(5, 0.35 * len(counts))))
        counts.sort_values().plot(kind="barh", ax=ax, color="#0f766e")
        ax.set_title(f"{label}: top {top_n} {column} values in selected RN")
        ax.set_xlabel("Selected RN count")
        ax.set_ylabel(column)
        ax.grid(axis="x", alpha=0.2)
        path = output_dir / f"{label}_top_{column}_rn.png"
        save_figure(fig, path)
        outputs[f"top_{column}_rn"] = str(path)
    return outputs


def plot_rn_sequence_lengths(rn: pd.DataFrame, label: str, output_dir: Path) -> dict[str, str]:
    outputs = {}
    columns = [column for column in ["CDR3b", "peptide"] if column in rn.columns]
    if not columns:
        return outputs
    fig, axes = plt.subplots(1, len(columns), figsize=(7 * len(columns), 5))
    if len(columns) == 1:
        axes = [axes]
    for ax, column in zip(axes, columns):
        lengths = rn[column].astype("string").fillna("").str.len()
        ax.hist(lengths, bins=min(40, max(5, lengths.nunique())), color="#9333ea", alpha=0.82)
        ax.set_title(f"{label}: selected RN {column} length")
        ax.set_xlabel(f"{column} length")
        ax.set_ylabel("Selected RN count")
        ax.grid(axis="y", alpha=0.2)
    path = output_dir / f"{label}_rn_sequence_lengths.png"
    save_figure(fig, path)
    outputs["rn_sequence_lengths"] = str(path)
    return outputs


def stream_metadata_counts(metadata_path: Path, columns: list[str], chunksize: int) -> dict[str, Counter]:
    counters = {column: Counter() for column in columns}
    header = pd.read_csv(metadata_path, nrows=0)
    available = [column for column in columns if column in header.columns]
    if not available:
        return counters
    for chunk in pd.read_csv(metadata_path, usecols=available, chunksize=chunksize):
        for column in available:
            counters[column].update(chunk[column].astype("string").fillna("missing"))
    return counters


def plot_full_vs_rn_categories(
    rn: pd.DataFrame,
    full_counts: dict[str, Counter],
    label: str,
    output_dir: Path,
    top_n: int,
) -> dict[str, str]:
    outputs = {}
    for column in ["peptide", "HLA"]:
        if column not in rn.columns or column not in full_counts or not full_counts[column]:
            continue
        rn_counts = rn[column].astype("string").fillna("missing").value_counts()
        top_values = rn_counts.head(top_n).index.tolist()
        full_total = sum(full_counts[column].values())
        rn_total = int(rn_counts.sum())
        plot_df = pd.DataFrame(
            {
                "value": top_values,
                "full_U_percent": [full_counts[column].get(value, 0) / full_total * 100 for value in top_values],
                "selected_RN_percent": [rn_counts.get(value, 0) / rn_total * 100 for value in top_values],
            }
        )
        x = np.arange(len(plot_df))
        width = 0.42
        fig, ax = plt.subplots(figsize=(max(10, 0.55 * len(plot_df)), 6))
        ax.bar(x - width / 2, plot_df["full_U_percent"], width=width, label="Full U", color="#60a5fa")
        ax.bar(x + width / 2, plot_df["selected_RN_percent"], width=width, label="Selected RN", color="#f97316")
        ax.set_xticks(x, plot_df["value"], rotation=45, ha="right")
        ax.set_title(f"{label}: full U vs selected RN {column} distribution")
        ax.set_ylabel("Percent of rows")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.2)
        path = output_dir / f"{label}_full_vs_rn_{column}.png"
        save_figure(fig, path)
        outputs[f"full_vs_rn_{column}"] = str(path)
    return outputs


def plot_heatmap(matrix: pd.DataFrame, title: str, path: Path, vmin: float = 0.0, vmax: float = 1.0) -> None:
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(matrix.columns)), max(5, 0.65 * len(matrix.index))))
    im = ax.imshow(matrix.to_numpy(dtype=float), cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xticks(np.arange(len(matrix.columns)), matrix.columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(matrix.index)), matrix.index)
    ax.set_title(title)
    for i in range(len(matrix.index)):
        for j in range(len(matrix.columns)):
            ax.text(j, i, f"{matrix.iloc[i, j]:.2f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save_figure(fig, path)


def jaccard_matrix(rn_sets: dict[str, set[int]]) -> pd.DataFrame:
    labels = list(rn_sets)
    matrix = pd.DataFrame(index=labels, columns=labels, dtype=float)
    for left in labels:
        for right in labels:
            union = rn_sets[left] | rn_sets[right]
            matrix.loc[left, right] = len(rn_sets[left] & rn_sets[right]) / len(union) if union else 0.0
    return matrix


def main() -> None:
    """Run RN output summarization and write all analysis products."""
    args = parse_args()
    args.analysis_dir.mkdir(parents=True, exist_ok=True)
    methods = discover_results(args.rn_output_dir)
    rng = np.random.default_rng(args.random_seed)
    full_counts = {}
    if args.metadata is not None:
        full_counts = stream_metadata_counts(args.metadata, ["peptide", "HLA"], args.chunksize)

    method_rows = []
    rn_sets: dict[str, set[int]] = {}
    sampled_confidence: dict[str, pd.Series] = {}
    sample_indices: np.ndarray | None = None
    output_manifest: dict[str, dict[str, str]] = {}

    for result in methods:
        print(f"Analyzing {result.label}...")
        summary = read_summary(result.summary_path)
        scores = read_scores(result.scores_path)
        rn = read_rn(result.rn_path)
        rn_indices = set(rn["u_index"].astype(int))
        rn_sets[result.label] = rn_indices

        if sample_indices is None:
            all_indices = scores["u_index"].to_numpy(dtype=np.int64)
            sample_size = min(args.correlation_sample_size, len(all_indices))
            sample_indices = rng.choice(all_indices, size=sample_size, replace=False)
        sampled = scores[scores["u_index"].isin(sample_indices)].set_index("u_index")["rn_confidence"]
        sampled_confidence[result.label] = sampled

        method_dir = args.analysis_dir / result.label
        method_dir.mkdir(parents=True, exist_ok=True)
        outputs = {}
        outputs.update(plot_score_distribution(scores, summary, result.label, method_dir, args.hist_bins))
        outputs.update(plot_rn_vs_nonrn(scores, rn_indices, result.label, method_dir, args.plot_sample_size, args.random_seed))
        outputs.update(plot_rn_category_counts(rn, result.label, method_dir, args.top_n))
        outputs.update(plot_rn_sequence_lengths(rn, result.label, method_dir))
        if full_counts:
            outputs.update(plot_full_vs_rn_categories(rn, full_counts, result.label, method_dir, args.top_n))
        output_manifest[result.label] = outputs

        method_rows.append(
            {
                "method": result.label,
                "total_u_rows": len(scores),
                "selected_rn_rows": len(rn),
                "rn_threshold": summary.get("selected_threshold"),
                "score_min": float(scores["rn_score"].min()),
                "score_median": float(scores["rn_score"].median()),
                "score_mean": float(scores["rn_score"].mean()),
                "score_max": float(scores["rn_score"].max()),
                "selected_confidence_min": float(rn["rn_confidence"].min()) if "rn_confidence" in rn else None,
                "selected_confidence_max": float(rn["rn_confidence"].max()) if "rn_confidence" in rn else None,
            }
        )

    method_summary = pd.DataFrame(method_rows)
    method_summary_path = args.analysis_dir / "method_summary.csv"
    method_summary.to_csv(method_summary_path, index=False, encoding="utf-8-sig")

    cross_outputs = {}
    if len(methods) > 1:
        confidence_frame = pd.DataFrame(sampled_confidence)
        corr = confidence_frame.corr(method="spearman")
        corr_path = args.analysis_dir / "rank_correlation_matrix.csv"
        corr.to_csv(corr_path, encoding="utf-8-sig")
        heatmap_path = args.analysis_dir / "rank_correlation_heatmap.png"
        plot_heatmap(corr, "Spearman correlation of RN confidence", heatmap_path, vmin=-1.0, vmax=1.0)
        cross_outputs["rank_correlation_matrix"] = str(corr_path)
        cross_outputs["rank_correlation_heatmap"] = str(heatmap_path)

        jaccard = jaccard_matrix(rn_sets)
        jaccard_path = args.analysis_dir / "rn_jaccard_matrix.csv"
        jaccard.to_csv(jaccard_path, encoding="utf-8-sig")
        heatmap_path = args.analysis_dir / "rn_jaccard_heatmap.png"
        plot_heatmap(jaccard, "Jaccard overlap of selected RN sets", heatmap_path, vmin=0.0, vmax=1.0)
        cross_outputs["rn_jaccard_matrix"] = str(jaccard_path)
        cross_outputs["rn_jaccard_heatmap"] = str(heatmap_path)

    summary = {
        "rn_output_dirs": [str(path) for path in args.rn_output_dir],
        "analysis_dir": str(args.analysis_dir),
        "methods": [result.label for result in methods],
        "method_summary": str(method_summary_path),
        "method_outputs": output_manifest,
        "cross_method_outputs": cross_outputs,
    }
    summary_path = args.analysis_dir / "analysis_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
