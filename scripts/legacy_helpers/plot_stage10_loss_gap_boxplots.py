"""Plot the combined stage-10 dataset-level loss-gap boxplot for three validation models."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rn_screener.validation import configure_plot_fonts, load_matplotlib_pyplot, save_figure

RAW_LOSS_GAP_COLUMN = "loss_gap_val_minus_train_mean"
RAW_LOSS_GAP_STD_COLUMN = "loss_gap_val_minus_train_std"
PLOT_VALUE_COLUMN = "plot_loss_gap_value"


@dataclass(frozen=True)
class ModelPlotSpec:
    classifier: str
    display_name: str
    color: str
    summary_path: Path


@dataclass(frozen=True)
class PlotConfig:
    normalization: str = "none"
    baseline_dataset_name: str = "random"
    output_dir: Path | None = None
    show_caption: bool = True
    show_x_axis_label: bool = True
    legend_anchor_x: float = 1.0
    legend_anchor_y: float = 1.0
    title_override: str | None = None
    x_tick_rotation: float = 0.0

    @property
    def uses_random_baseline(self) -> bool:
        return self.normalization in {
            "subtract_random_baseline",
            "divide_by_random_baseline",
            "zscore_random_baseline",
        }

    @property
    def metric_name(self) -> str:
        if self.normalization == "subtract_random_baseline":
            return "loss_gap_val_minus_train_mean_minus_random_baseline"
        if self.normalization == "divide_by_random_baseline":
            return "loss_gap_val_minus_train_mean_divided_by_random_baseline"
        if self.normalization == "zscore_random_baseline":
            return "loss_gap_val_minus_train_mean_zscore_against_random_baseline"
        return RAW_LOSS_GAP_COLUMN

    @property
    def title(self) -> str:
        if self.title_override is not None:
            return self.title_override
        if self.normalization == "subtract_random_baseline":
            return "Stage 10 Loss Gap Relative to Random Baseline Across 29 Datasets"
        if self.normalization == "divide_by_random_baseline":
            return "Stage 10 Loss Gap Ratio to Random Baseline Across 29 Datasets"
        if self.normalization == "zscore_random_baseline":
            return "Stage 10 Loss Gap Z-Scores Against Random Baseline Across 29 Datasets"
        return "Stage 10 Loss Gap Distribution Across 29 Datasets"

    @property
    def y_axis_label(self) -> str:
        if self.normalization == "subtract_random_baseline":
            return "Normalized loss gap ((val_loss - train_loss) - random baseline)"
        if self.normalization == "divide_by_random_baseline":
            return "Normalized loss gap ((val_loss - train_loss) / random baseline)"
        if self.normalization == "zscore_random_baseline":
            return "Z-score ((loss gap - random mean) / random std)"
        return "Loss gap (val_loss - train_loss)"

    @property
    def caption(self) -> str:
        if self.normalization == "subtract_random_baseline":
            return (
                "Caption: Each point represents one dataset for a given model, where the value is the "
                "5-fold mean stage-10 loss gap after subtracting that model's random-dataset loss gap. "
                "Boxes show the interquartile range, the center line shows the median, and whiskers "
                "extend to 1.5 x IQR."
            )
        if self.normalization == "divide_by_random_baseline":
            return (
                "Caption: Each point represents one dataset for a given model, where the value is the "
                "5-fold mean stage-10 loss gap divided by that model's random-dataset loss gap. "
                "Boxes show the interquartile range, the center line shows the median, and whiskers "
                "extend to 1.5 x IQR."
            )
        if self.normalization == "zscore_random_baseline":
            return (
                "Caption: Each point represents one dataset for a given model, where the value is the "
                "stage-10 loss-gap z-score computed as (dataset loss gap - random loss gap mean) / "
                "random loss gap std, using the random row's 5-fold loss-gap mean and std for that model. "
                "Boxes show the interquartile range, the center line shows the median, and whiskers "
                "extend to 1.5 x IQR."
            )
        return (
            "Caption: Each point represents one dataset for a given model, where the value is the "
            "5-fold mean loss gap (val_loss - train_loss) at Stage 10. Boxes show the interquartile "
            "range, the center line shows the median, and whiskers extend to 1.5 x IQR."
        )

    @property
    def output_dir_prefix(self) -> str:
        if self.normalization == "subtract_random_baseline":
            return "stage10_loss_gap_random_baseline_subtracted"
        if self.normalization == "divide_by_random_baseline":
            return "stage10_loss_gap_random_baseline_divided"
        if self.normalization == "zscore_random_baseline":
            return "stage10_loss_gap_random_baseline_zscore"
        return "stage10_loss_gap_combined"

    def normalization_notes(self) -> dict[str, Any]:
        if self.normalization == "subtract_random_baseline":
            return {
                "mode": self.normalization,
                "baseline_dataset_name": self.baseline_dataset_name,
                "definition": "dataset_loss_gap - random_loss_gap within each model at stage 10",
            }
        if self.normalization == "divide_by_random_baseline":
            return {
                "mode": self.normalization,
                "baseline_dataset_name": self.baseline_dataset_name,
                "definition": "dataset_loss_gap / random_loss_gap within each model at stage 10",
            }
        if self.normalization == "zscore_random_baseline":
            return {
                "mode": self.normalization,
                "baseline_dataset_name": self.baseline_dataset_name,
                "definition": "(dataset_loss_gap - random_loss_gap_mean) / random_loss_gap_std within each model at stage 10",
                "zscore_denominator_source": RAW_LOSS_GAP_STD_COLUMN,
            }
        return {"mode": self.normalization}


def repo_root() -> Path:
    return REPO_ROOT


def default_specs(base_dir: Path) -> list[ModelPlotSpec]:
    return [
        ModelPlotSpec(
            classifier="logistic",
            display_name="Logistic Regression",
            color="#2F6DB3",
            summary_path=base_dir
            / "fixed_stage_validation_logistic_cpu_stage10_all29_summary_20260516_230454"
            / "stage_history_analysis"
            / "dataset_stage_model_summary.csv",
        ),
        ModelPlotSpec(
            classifier="complement_nb",
            display_name="Complement Naive Bayes",
            color="#7B61B3",
            summary_path=base_dir
            / "fixed_stage_validation_complement_nb_cpu_stage10_all29_full_20260517_014314"
            / "stage_history_analysis"
            / "dataset_stage_model_summary.csv",
        ),
        ModelPlotSpec(
            classifier="random_forest",
            display_name="Random Forest",
            color="#E68613",
            summary_path=base_dir
            / "fixed_stage_validation_random_forest_cpu_stage10_all29_summary_20260515_105936"
            / "stage_history_analysis"
            / "dataset_stage_model_summary.csv",
        ),
    ]


def load_stage10_points(summary_path: Path, classifier: str) -> pd.DataFrame:
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary file does not exist: {summary_path}")
    frame = pd.read_csv(summary_path, encoding="utf-8-sig")
    required_columns = {"classifier", "dataset_name", "stage", RAW_LOSS_GAP_COLUMN, RAW_LOSS_GAP_STD_COLUMN}
    missing_columns = sorted(required_columns - set(frame.columns))
    if missing_columns:
        raise ValueError(f"{summary_path} is missing required columns: {missing_columns}")
    filtered = frame.loc[(frame["classifier"] == classifier) & (pd.to_numeric(frame["stage"], errors="coerce") == 10)].copy()
    if filtered.empty:
        raise ValueError(f"No stage=10 rows found for classifier '{classifier}' in {summary_path}")
    filtered = filtered.sort_values("dataset_name").reset_index(drop=True)
    dataset_count = int(filtered["dataset_name"].nunique())
    if dataset_count != 29:
        raise ValueError(
            f"Expected 29 unique datasets for classifier '{classifier}' at stage=10, found {dataset_count} in {summary_path}"
        )
    return filtered


def prepare_plot_points(points: pd.DataFrame, config: PlotConfig) -> tuple[pd.DataFrame, dict[str, float] | None]:
    prepared = points.copy()
    prepared[PLOT_VALUE_COLUMN] = prepared[RAW_LOSS_GAP_COLUMN].astype(float)
    baseline_stats: dict[str, float] | None = None

    if config.uses_random_baseline:
        baseline_rows = prepared.loc[prepared["dataset_name"] == config.baseline_dataset_name]
        if baseline_rows.empty:
            raise ValueError(
                f"Could not find baseline dataset '{config.baseline_dataset_name}' in stage-10 summary rows."
            )
        if len(baseline_rows) != 1:
            raise ValueError(
                f"Expected one baseline row for dataset '{config.baseline_dataset_name}', found {len(baseline_rows)}."
            )
        baseline_mean = float(baseline_rows[RAW_LOSS_GAP_COLUMN].iloc[0])
        baseline_std = float(baseline_rows[RAW_LOSS_GAP_STD_COLUMN].iloc[0])
        baseline_stats = {
            "mean": baseline_mean,
            "std": baseline_std,
        }

        if config.normalization == "subtract_random_baseline":
            prepared[PLOT_VALUE_COLUMN] = prepared[PLOT_VALUE_COLUMN] - baseline_mean
        elif config.normalization == "divide_by_random_baseline":
            if np.isclose(baseline_mean, 0.0):
                raise ValueError(
                    f"Cannot divide by random baseline because the stage-10 random loss gap is zero for "
                    f"dataset '{config.baseline_dataset_name}'."
                )
            prepared[PLOT_VALUE_COLUMN] = prepared[PLOT_VALUE_COLUMN] / baseline_mean
        elif config.normalization == "zscore_random_baseline":
            if np.isclose(baseline_std, 0.0):
                raise ValueError(
                    f"Cannot compute z-score because the stage-10 random loss-gap std is zero for "
                    f"dataset '{config.baseline_dataset_name}'."
                )
            prepared[PLOT_VALUE_COLUMN] = (prepared[PLOT_VALUE_COLUMN] - baseline_mean) / baseline_std

    return prepared, baseline_stats


def make_output_dir(base_dir: Path, config: PlotConfig) -> Path:
    if config.output_dir is not None:
        return config.output_dir
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return base_dir / f"{config.output_dir_prefix}_{timestamp}"


def render_combined_plot(
    specs: list[ModelPlotSpec],
    point_frames: dict[str, pd.DataFrame],
    baseline_by_model: dict[str, dict[str, float] | None],
    output_path: Path,
    config: PlotConfig,
) -> dict[str, Any]:
    plt = load_matplotlib_pyplot()
    configure_plot_fonts(plt)

    fig, ax = plt.subplots(figsize=(12.0, 7.2))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    positions = np.arange(1, len(specs) + 1, dtype=float)
    rng = np.random.default_rng(20260517)
    values_by_model = [point_frames[spec.classifier][PLOT_VALUE_COLUMN].to_numpy(dtype=float) for spec in specs]

    box = ax.boxplot(
        values_by_model,
        positions=positions.tolist(),
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#222222", "linewidth": 2.1},
        whiskerprops={"color": "#666666", "linewidth": 1.5},
        capprops={"color": "#666666", "linewidth": 1.5},
    )

    for patch, spec in zip(box["boxes"], specs):
        patch.set_facecolor(spec.color)
        patch.set_alpha(0.26)
        patch.set_edgecolor(spec.color)
        patch.set_linewidth(2.0)

    for position, spec, y_values in zip(positions, specs, values_by_model):
        x_values = rng.uniform(position - 0.16, position + 0.16, size=len(y_values))
        ax.scatter(
            x_values,
            y_values,
            s=52,
            color=spec.color,
            alpha=0.58,
            edgecolors="white",
            linewidths=0.7,
            zorder=3,
        )

        q1 = float(np.percentile(y_values, 25))
        q3 = float(np.percentile(y_values, 75))
        median = float(np.median(y_values))
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        whisker_low = float(np.min(y_values[y_values >= lower_bound]))
        whisker_high = float(np.max(y_values[y_values <= upper_bound]))

        ax.text(
            position + 0.23,
            median,
            f"Median = {median:.4f}",
            fontsize=11,
            color="#222222",
            ha="left",
            va="center",
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.82},
            zorder=4,
        )
        ax.text(
            position,
            whisker_high + 0.002,
            f"Range = [{whisker_low:.4f}, {whisker_high:.4f}]",
            fontsize=10.5,
            color="#4A4A4A",
            ha="center",
            va="bottom",
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "none", "alpha": 0.78},
            zorder=4,
        )

    ax.axhline(0.0, color="#6B6B6B", linewidth=1.0, linestyle="--", alpha=0.7, zorder=1)
    ax.set_xlim(0.4, float(len(specs)) + 0.6)
    ax.set_xticks(positions.tolist())
    ax.set_xticklabels([spec.display_name for spec in specs], fontsize=11, rotation=config.x_tick_rotation)
    ax.set_ylabel(config.y_axis_label, fontsize=12)
    if config.show_x_axis_label:
        ax.set_xlabel("Model", fontsize=12)
    ax.set_title(config.title, fontsize=15, fontweight="bold", pad=14)
    ax.grid(axis="y", alpha=0.22, linestyle=":", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor="#7A7A7A",
            markeredgecolor="white",
            markeredgewidth=0.7,
            markersize=7,
            label="Dataset point",
        ),
        Patch(facecolor="#BFBFBF", edgecolor="#7A7A7A", alpha=0.35, label="IQR"),
        Line2D([0], [0], color="#222222", linewidth=2.1, label="Median"),
        Line2D([0], [0], color="#666666", linewidth=1.5, label="Range within 1.5 x IQR"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(config.legend_anchor_x, config.legend_anchor_y),
        frameon=True,
        fontsize=10,
        borderpad=0.8,
        handlelength=2.0,
    )

    layout_rect = (0.03, 0.04, 0.98, 0.95)
    if config.show_caption:
        fig.text(
            0.5,
            0.02,
            config.caption,
            ha="center",
            va="bottom",
            fontsize=10,
            color="#404040",
            wrap=True,
        )
    else:
        layout_rect = (0.03, 0.03, 0.98, 0.95)
    fig.tight_layout(rect=layout_rect)
    save_figure(plt, fig, output_path)

    return {
        "title": config.title,
        "output_path": str(output_path),
        "legend": ["Dataset point", "IQR", "Median", "Range within 1.5 x IQR"],
        "models": [
            {
                "classifier": spec.classifier,
                "display_name": spec.display_name,
                "point_count": int(len(point_frames[spec.classifier])),
                "median_plot_value": float(np.median(point_frames[spec.classifier][PLOT_VALUE_COLUMN].to_numpy(dtype=float))),
                "mean_plot_value": float(np.mean(point_frames[spec.classifier][PLOT_VALUE_COLUMN].to_numpy(dtype=float))),
                "random_baseline_loss_gap": None if baseline_by_model[spec.classifier] is None else baseline_by_model[spec.classifier]["mean"],
                "random_baseline_loss_gap_std": None if baseline_by_model[spec.classifier] is None else baseline_by_model[spec.classifier]["std"],
            }
            for spec in specs
        ],
    }


def parse_args() -> PlotConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--normalization",
        choices=["none", "subtract-random-baseline", "divide-by-random-baseline", "zscore-random-baseline"],
        default="none",
        help="How to normalize stage-10 loss-gap values before plotting.",
    )
    parser.add_argument(
        "--baseline-dataset-name",
        default="random",
        help="Dataset name used as the baseline when subtract-random-baseline normalization is enabled.",
    )
    parser.add_argument(
        "--output-dir",
        help="Optional output directory to reuse instead of creating a timestamped one.",
    )
    parser.add_argument(
        "--hide-caption",
        action="store_true",
        help="Omit the bottom caption from the figure.",
    )
    parser.add_argument(
        "--hide-x-axis-label",
        action="store_true",
        help="Omit the x-axis label.",
    )
    parser.add_argument(
        "--legend-anchor-x",
        type=float,
        default=1.0,
        help="Legend anchor x-coordinate in axes space.",
    )
    parser.add_argument(
        "--legend-anchor-y",
        type=float,
        default=1.0,
        help="Legend anchor y-coordinate in axes space.",
    )
    parser.add_argument(
        "--title-override",
        help="Optional custom title for the figure.",
    )
    parser.add_argument(
        "--x-tick-rotation",
        type=float,
        default=0.0,
        help="Rotation angle for the model tick labels.",
    )
    args = parser.parse_args()
    return PlotConfig(
        normalization=args.normalization.replace("-", "_"),
        baseline_dataset_name=args.baseline_dataset_name,
        output_dir=None if args.output_dir is None else Path(args.output_dir),
        show_caption=not args.hide_caption,
        show_x_axis_label=not args.hide_x_axis_label,
        legend_anchor_x=args.legend_anchor_x,
        legend_anchor_y=args.legend_anchor_y,
        title_override=args.title_override,
        x_tick_rotation=args.x_tick_rotation,
    )


def main() -> None:
    config = parse_args()
    base_dir = repo_root() / "dataset_level_validation_outputs"
    output_dir = make_output_dir(base_dir, config)
    output_dir.mkdir(parents=True, exist_ok=True)

    specs = default_specs(base_dir)
    point_frames: dict[str, pd.DataFrame] = {}
    baseline_by_model: dict[str, dict[str, float] | None] = {}
    manifest_rows: list[dict[str, Any]] = []

    for spec in specs:
        points = load_stage10_points(spec.summary_path, spec.classifier)
        prepared_points, baseline_stats = prepare_plot_points(points, config)
        point_frames[spec.classifier] = prepared_points
        baseline_by_model[spec.classifier] = baseline_stats
        manifest_rows.append(
            {
                "classifier": spec.classifier,
                "display_name": spec.display_name,
                "point_count": int(len(prepared_points)),
                "median_plot_value": float(np.median(prepared_points[PLOT_VALUE_COLUMN].to_numpy(dtype=float))),
                "mean_plot_value": float(np.mean(prepared_points[PLOT_VALUE_COLUMN].to_numpy(dtype=float))),
                "random_baseline_loss_gap": None if baseline_stats is None else baseline_stats["mean"],
                "random_baseline_loss_gap_std": None if baseline_stats is None else baseline_stats["std"],
            }
        )

    combined_plot_path = output_dir / "stage10_loss_gap_combined_boxplot.png"
    combined_plot = render_combined_plot(specs, point_frames, baseline_by_model, combined_plot_path, config)

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "output_dir": str(output_dir),
        "stage": 10,
        "metric": config.metric_name,
        "source_metric": RAW_LOSS_GAP_COLUMN,
        "normalization": config.normalization_notes(),
        "notes": {
            "metric_definition": "val_loss - train_loss",
            "aggregation": "Each point is the mean loss gap across 5 folds for one dataset.",
            "plotted_value": config.y_axis_label,
        },
        "models": manifest_rows,
        "combined_figure": combined_plot,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
