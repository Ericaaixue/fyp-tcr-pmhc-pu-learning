"""Plot all-29-dataset staged metric envelopes for the current three models."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.interpolate import PchipInterpolator

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rn_screener.validation import load_matplotlib_pyplot


@dataclass(frozen=True)
class RunSpec:
    classifier: str
    display_name: str
    run_dir: Path


def default_run_specs(repo_root: Path) -> list[RunSpec]:
    base_dir = repo_root / "dataset_level_validation_outputs"
    return [
        RunSpec(
            classifier="logistic",
            display_name="Logistic Regression",
            run_dir=base_dir / "fixed_stage_validation_logistic_cpu_stage10_all29_summary_20260516_230454",
        ),
        RunSpec(
            classifier="random_forest",
            display_name="Random Forest",
            run_dir=base_dir / "fixed_stage_validation_random_forest_cpu_stage10_all29_summary_20260515_105936",
        ),
        RunSpec(
            classifier="complement_nb",
            display_name="Complement Naive Bayes",
            run_dir=base_dir / "fixed_stage_validation_complement_nb_cpu_stage10_all29_full_20260517_014314",
        ),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot smoothed train/validation envelopes across 29 datasets for selected staged metrics."
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["loss"],
        choices=["loss", "mcc"],
        help="Metrics to plot. Use 'loss', 'mcc', or both.",
    )
    parser.add_argument(
        "--combined-panel",
        action="store_true",
        help="Render loss and MCC as one left-right panel per model with point annotations.",
    )
    return parser.parse_args()


def load_dataset_stage_means(stage_history_path: Path) -> pd.DataFrame:
    if not stage_history_path.exists():
        raise FileNotFoundError(f"Stage history file does not exist: {stage_history_path}")
    frame = pd.read_csv(stage_history_path, encoding="utf-8-sig")
    if frame.empty:
        raise ValueError(f"Stage history is empty: {stage_history_path}")
    frame["stage"] = pd.to_numeric(frame["stage"], errors="coerce")
    frame = frame.dropna(subset=["stage"]).copy()
    frame["stage"] = frame["stage"].astype(int)
    grouped = (
        frame.groupby(["dataset_name", "stage"], dropna=False)
        .agg(
            train_loss_mean=("train_loss", "mean"),
            val_loss_mean=("val_loss", "mean"),
            train_mcc_mean=("train_mcc", "mean"),
            val_mcc_mean=("val_mcc", "mean"),
        )
        .reset_index()
        .sort_values(["dataset_name", "stage"])
        .reset_index(drop=True)
    )
    return grouped


def summarize_across_datasets(grouped: pd.DataFrame) -> pd.DataFrame:
    summary = (
        grouped.groupby("stage", dropna=False)
        .agg(
            dataset_count=("dataset_name", "nunique"),
            train_loss_mean=("train_loss_mean", "mean"),
            train_loss_q25=("train_loss_mean", lambda values: float(values.quantile(0.25))),
            train_loss_q75=("train_loss_mean", lambda values: float(values.quantile(0.75))),
            val_loss_mean=("val_loss_mean", "mean"),
            val_loss_q25=("val_loss_mean", lambda values: float(values.quantile(0.25))),
            val_loss_q75=("val_loss_mean", lambda values: float(values.quantile(0.75))),
            train_mcc_mean=("train_mcc_mean", "mean"),
            train_mcc_q25=("train_mcc_mean", lambda values: float(values.quantile(0.25))),
            train_mcc_q75=("train_mcc_mean", lambda values: float(values.quantile(0.75))),
            val_mcc_mean=("val_mcc_mean", "mean"),
            val_mcc_q25=("val_mcc_mean", lambda values: float(values.quantile(0.25))),
            val_mcc_q75=("val_mcc_mean", lambda values: float(values.quantile(0.75))),
        )
        .reset_index()
        .sort_values("stage")
        .reset_index(drop=True)
    )
    return summary


def smooth_xy(x_values: pd.Series, y_values: pd.Series, points: int = 300) -> tuple[list[float], list[float]]:
    x_raw = x_values.to_numpy(dtype=float)
    y_raw = y_values.to_numpy(dtype=float)
    if len(x_raw) < 2:
        return x_raw.tolist(), y_raw.tolist()
    x_dense = np.linspace(float(x_raw.min()), float(x_raw.max()), points)
    interpolator = PchipInterpolator(x_raw, y_raw)
    y_dense = interpolator(x_dense)
    return x_dense.tolist(), y_dense.tolist()


def model_colors_for(display_name: str) -> tuple[str, str]:
    model_colors = {
        "Logistic Regression": ("#2f6db3", "#d94f45"),
        "Random Forest": ("#e68613", "#3b9e77"),
        "Complement Naive Bayes": ("#7b61b3", "#2a9d8f"),
    }
    return model_colors[display_name]


def draw_metric_panel(ax: object, plt: object, summary: pd.DataFrame, display_name: str, metric_name: str, annotate: bool) -> None:
    train_color, val_color = model_colors_for(display_name)
    x_axis = summary["stage"]
    train_mean_col = f"train_{metric_name}_mean"
    train_q25_col = f"train_{metric_name}_q25"
    train_q75_col = f"train_{metric_name}_q75"
    val_mean_col = f"val_{metric_name}_mean"
    val_q25_col = f"val_{metric_name}_q25"
    val_q75_col = f"val_{metric_name}_q75"

    train_mean_x, train_mean_y = smooth_xy(x_axis, summary[train_mean_col])
    train_q25_x, train_q25_y = smooth_xy(x_axis, summary[train_q25_col])
    train_q75_x, train_q75_y = smooth_xy(x_axis, summary[train_q75_col])
    val_mean_x, val_mean_y = smooth_xy(x_axis, summary[val_mean_col])
    val_q25_x, val_q25_y = smooth_xy(x_axis, summary[val_q25_col])
    val_q75_x, val_q75_y = smooth_xy(x_axis, summary[val_q75_col])

    ax.fill_between(
        train_q25_x,
        train_q25_y,
        train_q75_y,
        color=train_color,
        alpha=0.16,
        zorder=1,
    )
    ax.plot(
        train_mean_x,
        train_mean_y,
        color=train_color,
        linewidth=2.8,
        zorder=3,
        solid_capstyle="round",
        solid_joinstyle="round",
    )
    ax.fill_between(
        val_q25_x,
        val_q25_y,
        val_q75_y,
        color=val_color,
        alpha=0.14,
        zorder=1,
    )
    ax.plot(
        val_mean_x,
        val_mean_y,
        color=val_color,
        linewidth=2.8,
        zorder=3,
        solid_capstyle="round",
        solid_joinstyle="round",
    )

    max_stage = int(summary["stage"].max())
    metric_label = "Mean loss" if metric_name == "loss" else "Mean MCC"
    y_label = "Log loss" if metric_name == "loss" else "MCC"
    train_points = summary[train_mean_col].to_numpy(dtype=float)
    val_points = summary[val_mean_col].to_numpy(dtype=float)
    stage_points = summary["stage"].to_numpy(dtype=float)

    ax.scatter(stage_points, train_points, color=train_color, s=18, zorder=4)
    ax.scatter(stage_points, val_points, color=val_color, s=18, zorder=4)
    ax.set_title(metric_label, fontsize=12, pad=10)
    ax.set_xlabel("Stage", fontsize=12)
    ax.set_ylabel(y_label, fontsize=12)
    ax.set_xlim(0.0, float(max_stage))
    ax.set_xticks(list(range(0, max_stage + 1)))
    if metric_name == "loss":
        ax.set_ylim(0.0, 1.0)
    else:
        ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.tick_params(axis="both", labelsize=11)

    if annotate:
        train_offset = (0, 8)
        val_offset = (0, -13)
        for x_point, y_point in zip(stage_points, train_points):
            if int(round(x_point)) not in {0, 1, 10}:
                continue
            ax.annotate(
                f"{y_point:.2f}",
                (x_point, y_point),
                textcoords="offset points",
                xytext=train_offset,
                ha="center",
                va="bottom",
                fontsize=11,
                color=train_color,
                bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.72},
                zorder=5,
            )
        for x_point, y_point in zip(stage_points, val_points):
            if int(round(x_point)) not in {0, 1, 10}:
                continue
            ax.annotate(
                f"{y_point:.2f}",
                (x_point, y_point),
                textcoords="offset points",
                xytext=val_offset,
                ha="center",
                va="top",
                fontsize=11,
                color=val_color,
                bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.72},
                zorder=5,
            )


def panel_legend_handles(plt: object, display_name: str) -> list[object]:
    train_color, val_color = model_colors_for(display_name)
    return [
        Patch(facecolor=train_color, edgecolor=train_color, alpha=0.16, label="Train IQR"),
        plt.Line2D([0], [0], color=train_color, linewidth=2.8, marker="o", markersize=4, label="Train mean"),
        Patch(facecolor=val_color, edgecolor=val_color, alpha=0.14, label="Val IQR"),
        plt.Line2D([0], [0], color=val_color, linewidth=2.8, marker="o", markersize=4, label="Val mean"),
    ]


def plot_metric_envelope(output_path: Path, display_name: str, summary: pd.DataFrame, metric_name: str) -> None:
    plt = load_matplotlib_pyplot()
    fig, ax = plt.subplots(figsize=(8.8, 5.4))
    draw_metric_panel(ax=ax, plt=plt, summary=summary, display_name=display_name, metric_name=metric_name, annotate=False)
    ax.legend(
        handles=panel_legend_handles(plt, display_name),
        loc="upper right",
        frameon=True,
        fontsize=10,
        handlelength=2.2,
        borderpad=0.8,
    )
    metric_label = "loss" if metric_name == "loss" else "MCC"
    fig.suptitle(f"{display_name} Staged Training {metric_label}", fontsize=15, fontweight="bold", y=0.97)
    fig.tight_layout(rect=(0.02, 0.03, 0.98, 0.9))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_combined_metric_panel(output_path: Path, display_name: str, summary: pd.DataFrame) -> None:
    plt = load_matplotlib_pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.6))
    draw_metric_panel(ax=axes[0], plt=plt, summary=summary, display_name=display_name, metric_name="loss", annotate=True)
    draw_metric_panel(ax=axes[1], plt=plt, summary=summary, display_name=display_name, metric_name="mcc", annotate=True)

    fig.legend(
        handles=panel_legend_handles(plt, display_name),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.99),
        frameon=True,
        fontsize=10,
        handlelength=2.2,
        borderpad=0.8,
    )
    fig.suptitle(f"{display_name} Staged Training Curves", fontsize=15, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0.02, 0.03, 0.98, 0.92))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    repo_root = REPO_ROOT
    output_dir = (
        repo_root
        / "dataset_level_validation_outputs"
        / f"all29_metric_envelopes_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, object] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "output_dir": str(output_dir),
        "metrics": list(args.metrics),
        "combined_panel": bool(args.combined_panel),
        "plots": {},
        "summaries": {},
        "notes": {
            "train_line": "Mean train loss across 29 datasets at each stage.",
            "train_band": "Interquartile range (25%-75%) of dataset-level train loss at each stage.",
            "val_line": "Mean validation loss across 29 datasets at each stage.",
            "val_band": "Interquartile range (25%-75%) of dataset-level validation loss at each stage.",
            "mcc_train_line": "Mean train MCC across 29 datasets at each stage.",
            "mcc_train_band": "Interquartile range (25%-75%) of dataset-level train MCC at each stage.",
            "mcc_val_line": "Mean validation MCC across 29 datasets at each stage.",
            "mcc_val_band": "Interquartile range (25%-75%) of dataset-level validation MCC at each stage.",
        },
    }

    for spec in default_run_specs(repo_root):
        stage_history_path = spec.run_dir / spec.classifier / "aggregate" / "stage_history.csv"
        grouped = load_dataset_stage_means(stage_history_path)
        summary = summarize_across_datasets(grouped)

        summary_path = output_dir / f"{spec.classifier}_metric_envelope_summary.csv"
        summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

        plot_rows: dict[str, str] = {}
        if args.combined_panel:
            combined_path = output_dir / f"{spec.classifier}_all29_loss_mcc_panel.png"
            plot_combined_metric_panel(combined_path, spec.display_name, summary)
            plot_rows["loss_mcc_panel"] = str(combined_path)
        else:
            for metric_name in args.metrics:
                plot_path = output_dir / f"{spec.classifier}_all29_{metric_name}_envelope.png"
                plot_metric_envelope(plot_path, spec.display_name, summary, metric_name)
                plot_rows[metric_name] = str(plot_path)

        manifest["plots"][spec.classifier] = plot_rows
        manifest["summaries"][spec.classifier] = str(summary_path)

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
