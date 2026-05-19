"""Generate reference-style stage-10 test-MCC bar plots for the three validation models."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rn_screener.validation import configure_plot_fonts, load_matplotlib_pyplot, save_figure


STRATEGY_COLORS = {
    "random": "#4D68C8",
    "topk": "#B64F46",
    "score_proportional": "#6B85AE",
    "peptide_balanced": "#6D9698",
    "hla_peptide_balanced": "#D2B04F",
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


@dataclass(frozen=True)
class ModelPlotSpec:
    classifier: str
    display_name: str
    summary_metrics_path: Path


@dataclass(frozen=True)
class PlotRow:
    label: str
    method: str
    strategy: str
    value: float


def repo_root() -> Path:
    return REPO_ROOT


def default_specs(base_dir: Path) -> list[ModelPlotSpec]:
    return [
        ModelPlotSpec(
            classifier="logistic",
            display_name="logistic",
            summary_metrics_path=base_dir
            / "fixed_stage_validation_logistic_cpu_stage10_all29_summary_20260516_230454"
            / "logistic"
            / "summary_metrics.csv",
        ),
        ModelPlotSpec(
            classifier="complement_nb",
            display_name="complement_nb",
            summary_metrics_path=base_dir
            / "fixed_stage_validation_complement_nb_cpu_stage10_all29_full_20260517_014314"
            / "complement_nb"
            / "summary_metrics.csv",
        ),
        ModelPlotSpec(
            classifier="random_forest",
            display_name="random_forest",
            summary_metrics_path=base_dir
            / "fixed_stage_validation_random_forest_cpu_stage10_all29_summary_20260515_105936"
            / "random_forest"
            / "summary_metrics.csv",
        ),
    ]


def make_output_dir(base_dir: Path) -> Path:
    return base_dir / f"stage10_test_mcc_reference_style_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def validate_columns(frame: pd.DataFrame, path: Path) -> None:
    required = {
        "strategy_name",
        "pu_method",
        "sampling_strategy",
        "classifier",
        "mcc_mean",
        "fixed_stage",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns in {path}: {missing}")


def load_stage10_summary(spec: ModelPlotSpec) -> pd.DataFrame:
    path = spec.summary_metrics_path
    if not path.exists():
        raise FileNotFoundError(f"summary_metrics.csv not found: {path}")

    frame = pd.read_csv(path, encoding="utf-8-sig")
    validate_columns(frame, path)
    frame["mcc_mean"] = pd.to_numeric(frame["mcc_mean"], errors="coerce")
    frame["fixed_stage"] = pd.to_numeric(frame["fixed_stage"], errors="coerce")
    filtered = frame.loc[
        (frame["classifier"] == spec.classifier)
        & (frame["fixed_stage"] == 10)
    ].dropna(subset=["mcc_mean"]).copy()
    if filtered.empty:
        raise ValueError(f"No stage-10 rows found for classifier '{spec.classifier}' in {path}")

    dataset_count = int(filtered["strategy_name"].nunique())
    if dataset_count != 29:
        raise ValueError(
            f"Expected 29 datasets for classifier '{spec.classifier}', found {dataset_count} in {path}"
        )
    return filtered


def build_rows(frame: pd.DataFrame, strategies: list[str]) -> list[PlotRow]:
    subset = frame[frame["sampling_strategy"].isin(strategies)].copy()
    rows: list[PlotRow] = []
    for row in subset.itertuples(index=False):
        method = str(row.pu_method)
        strategy = str(row.sampling_strategy)
        rows.append(
            PlotRow(
                label=f"{METHOD_LABELS.get(method, method)}\n{STRATEGY_LABELS[strategy]}",
                method=method,
                strategy=strategy,
                value=float(row.mcc_mean),
            )
        )
    rows.sort(key=lambda item: item.value, reverse=True)
    return rows


def random_row(frame: pd.DataFrame) -> PlotRow:
    random_frame = frame[
        (frame["pu_method"] == "global_random") & (frame["sampling_strategy"] == "random")
    ]
    if random_frame.empty:
        raise ValueError("Could not find random baseline in summary_metrics.csv")
    row = random_frame.iloc[0]
    return PlotRow(
        label="random",
        method="global_random",
        strategy="random",
        value=float(row["mcc_mean"]),
    )


def annotate_bar(ax: Any, x: float, value: float) -> None:
    ax.text(
        x,
        max(0.03, value - 0.085),
        f"{value:.3f}",
        rotation=90,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#1F2937",
        fontweight="bold",
        zorder=5,
    )


def style_axis(ax: Any, title: str, baseline: float) -> None:
    ax.set_title(title, fontsize=22, fontweight="bold", pad=10)
    ax.set_ylabel("Test MCC", fontsize=15)
    ax.set_ylim(-0.08, 1.05)
    ax.grid(axis="y", color="#D7E2F2", linewidth=1.0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9CA3AF")
    ax.spines["bottom"].set_color("#9CA3AF")
    ax.axhline(baseline, color="#7095FF", linewidth=1.6, linestyle=(0, (5, 4)), zorder=1)
    ax.text(
        0.98,
        baseline + 0.012,
        f"random baseline MCC = {baseline:.3f}",
        color="#4F74DD",
        fontsize=11,
        fontweight="bold",
        ha="right",
        va="bottom",
        transform=ax.get_yaxis_transform(),
    )


def plot_row(ax: Any, title: str, rows: list[PlotRow], baseline_row: PlotRow) -> None:
    all_rows = [baseline_row] + rows
    x_positions = list(range(len(all_rows)))
    labels = [row.label for row in all_rows]
    values = [row.value for row in all_rows]
    colors = [STRATEGY_COLORS[row.strategy] for row in all_rows]

    ax.bar(
        x_positions,
        values,
        color=colors,
        edgecolor="#444444",
        linewidth=0.8,
        zorder=3,
    )
    for x, value in zip(x_positions, values):
        annotate_bar(ax, float(x), value)
    ax.set_xticks(x_positions, labels, rotation=60, ha="right", rotation_mode="anchor")
    style_axis(ax, title, baseline_row.value)


def render_plot(spec: ModelPlotSpec, frame: pd.DataFrame, output_path: Path) -> dict[str, Any]:
    plt = load_matplotlib_pyplot()
    configure_plot_fonts(plt)

    baseline = random_row(frame)
    fig, axes = plt.subplots(2, 1, figsize=(14.8, 12.8))
    fig.patch.set_facecolor("white")

    legend_handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=STRATEGY_COLORS[key], edgecolor="#444444", linewidth=0.8)
        for key in STRATEGY_LABELS
    ]

    fig.suptitle(
        f"Stage 10 Test MCC by reliable-negative dataset ({spec.display_name})",
        fontsize=19,
        fontweight="bold",
        y=0.972,
    )
    fig.legend(
        legend_handles,
        [STRATEGY_LABELS[key] for key in STRATEGY_LABELS],
        title="Sampling strategy",
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        frameon=False,
        fontsize=11,
        title_fontsize=12.5,
        handlelength=1.1,
    )

    for ax, (row_title, strategies) in zip(axes, ROW_SPECS):
        plot_row(ax, row_title, build_rows(frame, strategies), baseline)

    fig.tight_layout(rect=(0.03, 0.03, 0.98, 0.925), h_pad=2.8)
    save_figure(plt, fig, output_path)

    return {
        "classifier": spec.classifier,
        "display_name": spec.display_name,
        "output_path": str(output_path),
        "random_baseline_mcc": baseline.value,
    }


def main() -> None:
    base_dir = repo_root() / "dataset_level_validation_outputs"
    output_dir = make_output_dir(base_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    figures: list[dict[str, Any]] = []
    for spec in default_specs(base_dir):
        frame = load_stage10_summary(spec)
        output_path = output_dir / f"stage10_test_mcc_reference_{spec.classifier}.png"
        figures.append(render_plot(spec, frame, output_path))

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "output_dir": str(output_dir),
        "stage": 10,
        "metric": "test_mcc_mean",
        "notes": {
            "figure_style": "Reference-style two-row bar plot matching the provided example layout.",
            "bar_definition": "Each bar is the 5-fold mean test MCC from summary_metrics.csv at fixed stage 10.",
        },
        "figures": figures,
        "source_files": {
            spec.classifier: str(spec.summary_metrics_path) for spec in default_specs(base_dir)
        },
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
