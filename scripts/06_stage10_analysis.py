"""Generate stage-level model-vs-dataset metric tables for the three validation models."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import Rectangle

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rn_screener.validation import configure_plot_fonts, load_matplotlib_pyplot, save_figure


METHOD_ORDER = [
    "biased_svm",
    "knn",
    "nnpu",
    "rocchio",
    "spy",
    "upu",
    "weighted_logistic",
]

STRATEGY_ORDER = [
    "topk",
    "score_proportional",
    "peptide_balanced",
    "hla_peptide_balanced",
]

STRATEGY_LABELS = {
    "topk": "top-k",
    "score_proportional": "score-proportional",
    "peptide_balanced": "peptide-balanced",
    "hla_peptide_balanced": "HLA-peptide-balanced",
}

STRATEGY_GROUP_LABELS = {
    "topk": "Score-guided sampling",
    "score_proportional": "Score-guided sampling",
    "peptide_balanced": "Distribution-balanced sampling",
    "hla_peptide_balanced": "Distribution-balanced sampling",
}

STRATEGY_ACCENT_COLORS = {
    "topk": "#D97706",
    "score_proportional": "#0F766E",
    "peptide_balanced": "#BE185D",
    "hla_peptide_balanced": "#2563EB",
    "random": "#6B7280",
}


@dataclass(frozen=True)
class ModelPlotSpec:
    """Describe one classifier row in the model table."""

    classifier: str
    display_name: str
    summary_path: Path


@dataclass(frozen=True)
class MetricSpec:
    """Describe one renderable metric."""

    key: str
    column: str
    title_label: str
    colorbar_label: str
    file_stub: str
    metric_definition: str
    aggregation_note: str
    cmap: str
    centered_zero: bool
    cmap_min: float = 0.0
    cmap_max: float = 1.0


METRIC_SPECS = {
    "mcc_gap": MetricSpec(
        key="mcc_gap",
        column="mcc_gap_train_minus_val_mean",
        title_label="MCC Gap",
        colorbar_label="MCC gap (train_mcc - val_mcc)",
        file_stub="mcc_gap",
        metric_definition="train_mcc - val_mcc",
        aggregation_note="Each cell is the mean MCC gap across 5 folds for one dataset at the selected stage.",
        cmap="RdBu_r",
        centered_zero=True,
    ),
    "val_loss": MetricSpec(
        key="val_loss",
        column="val_loss_mean",
        title_label="Validation Loss",
        colorbar_label="Validation loss",
        file_stub="val_loss",
        metric_definition="Mean validation loss at the selected stage.",
        aggregation_note="Each cell is the mean validation loss across 5 folds for one dataset at the selected stage.",
        cmap="GnBu",
        centered_zero=False,
    ),
    "val_mcc": MetricSpec(
        key="val_mcc",
        column="val_mcc_mean",
        title_label="Validation MCC",
        colorbar_label="Validation MCC",
        file_stub="val_mcc",
        metric_definition="Mean validation MCC at the selected stage.",
        aggregation_note="Each cell is the mean validation MCC across 5 folds for one dataset at the selected stage.",
        cmap="YlGn",
        centered_zero=False,
        cmap_min=0.10,
        cmap_max=0.78,
    ),
}


def repo_root() -> Path:
    return REPO_ROOT


def default_specs(base_dir: Path) -> list[ModelPlotSpec]:
    """Return the default stage-history summary paths for the three local models."""
    return [
        ModelPlotSpec(
            classifier="logistic",
            display_name="Logistic Regression",
            summary_path=base_dir
            / "fixed_stage_validation_logistic_cpu_stage10_all29_summary_20260516_230454"
            / "stage_history_analysis"
            / "dataset_stage_model_summary.csv",
        ),
        ModelPlotSpec(
            classifier="complement_nb",
            display_name="Complement Naive Bayes",
            summary_path=base_dir
            / "fixed_stage_validation_complement_nb_cpu_stage10_all29_full_20260517_014314"
            / "stage_history_analysis"
            / "dataset_stage_model_summary.csv",
        ),
        ModelPlotSpec(
            classifier="random_forest",
            display_name="Random Forest",
            summary_path=base_dir
            / "fixed_stage_validation_random_forest_cpu_stage10_all29_summary_20260515_105936"
            / "stage_history_analysis"
            / "dataset_stage_model_summary.csv",
        ),
    ]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the stage-level tables."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate stage-level model-vs-dataset tables for selected metrics "
            "using the 29 dataset summaries from dataset_stage_model_summary.csv."
        )
    )
    parser.add_argument(
        "--stage",
        type=int,
        default=10,
        help="Stage to render from dataset_stage_model_summary.csv. Defaults to 10.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["mcc_gap"],
        choices=sorted(METRIC_SPECS),
        help=(
            "Metrics to render. Use one or more of: "
            + ", ".join(sorted(METRIC_SPECS))
            + ". Defaults to mcc_gap for backward compatibility."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory. Defaults to a timestamped folder under dataset_level_validation_outputs.",
    )
    return parser.parse_args()


def make_output_dir(base_dir: Path, stage: int) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return base_dir / f"stage{stage}_metric_tables_{timestamp}"


def required_columns(metric_spec: MetricSpec) -> set[str]:
    return {"classifier", "dataset_name", "stage", metric_spec.column}


def load_stage_points(summary_path: Path, classifier: str, stage: int, metric_spec: MetricSpec) -> pd.DataFrame:
    """Load one model's dataset-level stage summary for a single stage and metric."""
    if not summary_path.exists():
        raise FileNotFoundError(f"Summary file does not exist: {summary_path}")
    frame = pd.read_csv(summary_path, encoding="utf-8-sig")
    missing_columns = sorted(required_columns(metric_spec) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"{summary_path} is missing required columns: {missing_columns}")

    filtered = frame.loc[
        (frame["classifier"] == classifier) & (pd.to_numeric(frame["stage"], errors="coerce") == stage)
    ].copy()
    if filtered.empty:
        raise ValueError(f"No stage={stage} rows found for classifier '{classifier}' in {summary_path}")

    filtered[metric_spec.column] = pd.to_numeric(filtered[metric_spec.column], errors="coerce")
    filtered = filtered.dropna(subset=[metric_spec.column]).copy()
    filtered = filtered.sort_values("dataset_name").reset_index(drop=True)

    dataset_count = int(filtered["dataset_name"].nunique())
    if dataset_count != 29:
        raise ValueError(
            f"Expected 29 unique datasets for classifier '{classifier}' at stage={stage}, "
            f"found {dataset_count} in {summary_path}"
        )
    return filtered[["dataset_name", metric_spec.column]].rename(columns={metric_spec.column: classifier})


def infer_dataset_strategy(name: str) -> str:
    """Infer the sampling strategy from one dataset name."""
    if name == "random":
        return "random"
    for strategy in ["hla_peptide_balanced", "score_proportional", "peptide_balanced", "topk"]:
        if name.endswith(f"_{strategy}"):
            return strategy
    raise ValueError(f"Could not infer sampling strategy from dataset name: {name}")


def infer_dataset_method(name: str) -> str:
    """Infer the source method from one dataset name."""
    strategy = infer_dataset_strategy(name)
    if strategy == "random":
        return "global_random"
    suffix = f"_{strategy}"
    return name[: -len(suffix)]


def dataset_sort_key(name: str) -> tuple[int, int, int, str]:
    """Place random first, then order datasets by strategy block and method."""
    strategy = infer_dataset_strategy(name)
    if strategy == "random":
        return (0, -1, -1, name)
    method = infer_dataset_method(name)
    try:
        strategy_index = STRATEGY_ORDER.index(strategy)
    except ValueError as exc:
        raise ValueError(f"Unsupported strategy in dataset ordering: {strategy}") from exc
    try:
        method_index = METHOD_ORDER.index(method)
    except ValueError as exc:
        raise ValueError(f"Unsupported method in dataset ordering: {method}") from exc
    return (1, strategy_index, method_index, name)


def strategy_blocks(dataset_names: list[str]) -> list[dict[str, Any]]:
    """Build contiguous column blocks for strategy-colored top labels."""
    blocks: list[dict[str, Any]] = []
    index = 0
    while index < len(dataset_names):
        strategy = infer_dataset_strategy(dataset_names[index])
        start = index
        while index < len(dataset_names) and infer_dataset_strategy(dataset_names[index]) == strategy:
            index += 1
        blocks.append(
            {
                "strategy": strategy,
                "start": start,
                "count": index - start,
            }
        )
    return blocks


def sampling_group_spans(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse contiguous strategy blocks into the two higher-level sampling groups."""
    spans: list[dict[str, Any]] = []
    index = 0
    while index < len(blocks):
        group_label = STRATEGY_GROUP_LABELS.get(blocks[index]["strategy"])
        if group_label is None:
            index += 1
            continue
        start = blocks[index]["start"]
        end = start + blocks[index]["count"]
        index += 1
        while index < len(blocks) and STRATEGY_GROUP_LABELS.get(blocks[index]["strategy"]) == group_label:
            end = blocks[index]["start"] + blocks[index]["count"]
            index += 1
        spans.append({"label": group_label, "start": start, "end": end})
    return spans


def build_dataset_matrix(specs: list[ModelPlotSpec], stage: int, metric_spec: MetricSpec) -> pd.DataFrame:
    """Combine all model summaries into one dataset x model matrix."""
    combined: pd.DataFrame | None = None
    expected_datasets: set[str] | None = None

    for spec in specs:
        current = load_stage_points(spec.summary_path, spec.classifier, stage, metric_spec)
        current_datasets = set(current["dataset_name"])
        if expected_datasets is None:
            expected_datasets = current_datasets
        elif current_datasets != expected_datasets:
            missing = sorted(expected_datasets - current_datasets)
            extra = sorted(current_datasets - expected_datasets)
            raise ValueError(
                f"Dataset mismatch for classifier '{spec.classifier}'. Missing: {missing}. Extra: {extra}."
            )
        combined = current if combined is None else combined.merge(current, on="dataset_name", how="inner")

    if combined is None:
        raise ValueError("No model summaries were loaded.")

    combined = combined.sort_values("dataset_name", key=lambda values: values.map(dataset_sort_key)).reset_index(drop=True)
    return combined


def build_model_table(dataset_matrix: pd.DataFrame, specs: list[ModelPlotSpec]) -> pd.DataFrame:
    """Convert a dataset x model frame into a model x dataset table."""
    classifier_names = [spec.classifier for spec in specs]
    display_names = [spec.display_name for spec in specs]
    values = dataset_matrix[classifier_names].to_numpy(dtype=float).T
    return pd.DataFrame(values, index=display_names, columns=dataset_matrix["dataset_name"].tolist())


def compute_norm(values: np.ndarray, metric_spec: MetricSpec) -> tuple[Normalize | TwoSlopeNorm, float, float]:
    """Build a color normalization for the current metric."""
    value_min = float(np.nanmin(values))
    value_max = float(np.nanmax(values))
    if metric_spec.centered_zero:
        abs_limit = max(abs(value_min), abs(value_max))
        if abs_limit == 0.0:
            abs_limit = 1e-6
        return TwoSlopeNorm(vmin=-abs_limit, vcenter=0.0, vmax=abs_limit), value_min, value_max

    if value_min == value_max:
        padding = 1e-6 if value_min == 0.0 else abs(value_min) * 0.01
        value_min -= padding
        value_max += padding
    return Normalize(vmin=value_min, vmax=value_max), value_min, value_max


def resolve_cmap(metric_spec: MetricSpec) -> Any:
    """Return the metric colormap, optionally truncated to a softer range."""
    base_cmap = matplotlib.colormaps[metric_spec.cmap]
    if metric_spec.cmap_min == 0.0 and metric_spec.cmap_max == 1.0:
        return base_cmap
    color_points = np.linspace(metric_spec.cmap_min, metric_spec.cmap_max, 256)
    return mcolors.LinearSegmentedColormap.from_list(
        f"{metric_spec.key}_truncated",
        base_cmap(color_points),
    )


def choose_text_color(value: float, norm: Normalize | TwoSlopeNorm, metric_spec: MetricSpec) -> str:
    """Use white text on darker cells and dark text on lighter cells."""
    normalized = float(norm(value))
    if metric_spec.centered_zero:
        return "white" if abs(normalized - 0.5) >= 0.27 else "#111827"
    return "white" if normalized >= 0.58 else "#111827"


def format_cell_value(value: float) -> str:
    """Format one cell value and collapse negative zero to plain zero."""
    formatted = f"{value:.3f}"
    return "0.000" if formatted == "-0.000" else formatted


def render_metric_table(
    table: pd.DataFrame,
    specs: list[ModelPlotSpec],
    metric_spec: MetricSpec,
    stage: int,
    output_path: Path,
) -> dict[str, Any]:
    """Render one model-vs-dataset heatmap table and return summary metadata."""
    plt = load_matplotlib_pyplot()
    configure_plot_fonts(plt)

    display_table = table.transpose().copy()
    dataset_names = list(display_table.index)
    display_names = list(display_table.columns)
    values = display_table.to_numpy(dtype=float)
    blocks = strategy_blocks(dataset_names)
    group_spans = sampling_group_spans(blocks)
    norm, value_min, value_max = compute_norm(values, metric_spec)
    cmap = resolve_cmap(metric_spec)

    fig_height = max(11.5, 0.36 * len(dataset_names) + 2.9)
    fig = plt.figure(figsize=(14.8, fig_height))
    grid = fig.add_gridspec(
        nrows=1,
        ncols=5,
        width_ratios=[1.15, 0.62, 2.3, 6.8, 0.34],
        wspace=0.03,
    )
    ax = fig.add_subplot(grid[0, 3])
    strategy_ax = fig.add_subplot(grid[0, 1], sharey=ax)
    group_ax = fig.add_subplot(grid[0, 0], sharey=ax)
    spacer_ax = fig.add_subplot(grid[0, 2], sharey=ax)
    color_ax = fig.add_subplot(grid[0, 4])

    fig.patch.set_facecolor("#FAF8F2")
    ax.set_facecolor("white")
    strategy_ax.set_facecolor("none")
    group_ax.set_facecolor("none")
    spacer_ax.set_facecolor("none")

    image = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")

    ax.set_xticks(np.arange(len(display_names)))
    ax.set_xticklabels(display_names, fontsize=14, rotation=18, ha="center")
    ax.set_yticks(np.arange(len(dataset_names)))
    ax.set_yticklabels(dataset_names, fontsize=11.8)
    ax.tick_params(axis="y", pad=7)
    ax.set_xlabel("")
    ax.set_ylabel("Dataset", fontsize=15, labelpad=105, color="#111827", fontweight="bold")
    fig.suptitle(
        f"Stage {stage} {metric_spec.title_label} Table Across 29 Datasets",
        fontsize=19,
        fontweight="bold",
        x=0.58,
        y=0.985,
    )

    ax.set_xticks(np.arange(-0.5, len(display_names), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(dataset_names), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.25)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D1D5DB")
    ax.spines["bottom"].set_color("#D1D5DB")

    strategy_ax.set_xlim(0.0, 1.0)
    strategy_ax.set_ylim(ax.get_ylim())
    strategy_ax.set_xticks([])
    strategy_ax.tick_params(left=False, labelleft=False)
    for spine in strategy_ax.spines.values():
        spine.set_visible(False)

    spacer_ax.set_xlim(0.0, 1.0)
    spacer_ax.set_ylim(ax.get_ylim())
    spacer_ax.set_xticks([])
    spacer_ax.tick_params(left=False, labelleft=False)
    for spine in spacer_ax.spines.values():
        spine.set_visible(False)

    for block in blocks:
        strategy = block["strategy"]
        color = STRATEGY_ACCENT_COLORS[strategy]
        start = block["start"]
        count = block["count"]
        strategy_ax.add_patch(
            Rectangle(
                (0.05, start - 0.5),
                0.9,
                count,
                facecolor=color,
                edgecolor="white",
                linewidth=1.2,
            )
        )
        label = "random" if strategy == "random" else STRATEGY_LABELS[strategy]
        strategy_ax.text(
            0.5,
            start + (count - 1) / 2,
            label,
            rotation=45,
            ha="center",
            va="center",
            fontsize=10.8,
            color="#111827",
            fontweight="bold",
        )

    group_ax.set_xlim(0.0, 1.0)
    group_ax.set_ylim(ax.get_ylim())
    group_ax.set_xticks([])
    group_ax.tick_params(left=False, labelleft=False)
    for spine in group_ax.spines.values():
        spine.set_visible(False)

    for span in group_spans:
        group_ax.text(
            0.9,
            (span["start"] + span["end"] - 1) / 2,
            span["label"],
            rotation=90,
            ha="center",
            va="center",
            fontsize=13.2,
            color="#374151",
            fontweight="bold",
        )

    for row_index, dataset_name in enumerate(dataset_names):
        for col_index, model_name in enumerate(display_names):
            value = float(display_table.loc[dataset_name, model_name])
            ax.text(
                col_index,
                row_index,
                format_cell_value(value),
                ha="center",
                va="center",
                fontsize=10.8,
                color=choose_text_color(value, norm, metric_spec),
                fontweight="bold",
            )

    colorbar = fig.colorbar(image, cax=color_ax)
    colorbar.set_label(metric_spec.colorbar_label, fontsize=12.5)
    colorbar.ax.tick_params(labelsize=11)

    fig.subplots_adjust(left=0.045, right=0.965, top=0.945, bottom=0.08)
    save_figure(plt, fig, output_path)

    return {
        "title": f"Stage {stage} {metric_spec.title_label} Table Across 29 Datasets",
        "output_path": str(output_path),
        "metric_key": metric_spec.key,
        "metric_column": metric_spec.column,
        "metric_definition": metric_spec.metric_definition,
        "value_min": float(np.nanmin(values)),
        "value_max": float(np.nanmax(values)),
        "datasets": dataset_names,
        "models": [spec.display_name for spec in specs],
        "strategy_blocks": blocks,
    }


def write_table_csv(table: pd.DataFrame, output_path: Path) -> None:
    """Write the rendered table as a CSV with model rows and dataset columns."""
    table.to_csv(output_path, index_label="model", encoding="utf-8-sig")


def main() -> None:
    """Build the requested stage-level tables and write a compact manifest."""
    args = parse_args()
    base_dir = repo_root() / "dataset_level_validation_outputs"
    output_dir = args.output_dir.resolve() if args.output_dir else make_output_dir(base_dir, args.stage)
    output_dir.mkdir(parents=True, exist_ok=True)

    specs = default_specs(base_dir)
    manifest: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "output_dir": str(output_dir),
        "stage": int(args.stage),
        "requested_metrics": list(args.metrics),
        "source_files": {spec.classifier: str(spec.summary_path) for spec in specs},
        "tables": {},
    }

    for metric_key in args.metrics:
        metric_spec = METRIC_SPECS[metric_key]
        dataset_matrix = build_dataset_matrix(specs, stage=args.stage, metric_spec=metric_spec)
        table = build_model_table(dataset_matrix, specs)

        figure_path = output_dir / f"stage{args.stage}_{metric_spec.file_stub}_table.png"
        table_path = output_dir / f"stage{args.stage}_{metric_spec.file_stub}_table.csv"
        figure_summary = render_metric_table(
            table=table,
            specs=specs,
            metric_spec=metric_spec,
            stage=args.stage,
            output_path=figure_path,
        )
        write_table_csv(table, table_path)

        manifest["tables"][metric_key] = {
            "metric_column": metric_spec.column,
            "metric_definition": metric_spec.metric_definition,
            "aggregation": metric_spec.aggregation_note,
            "figure": figure_summary,
            "csv_path": str(table_path),
            "table_preview": table.reset_index(names="model").to_dict(orient="records"),
        }

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
