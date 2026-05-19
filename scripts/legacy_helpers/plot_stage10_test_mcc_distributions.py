"""Plot three stage-10 test-MCC figures across 29 datasets for the validation models."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rn_screener.validation import configure_plot_fonts, load_matplotlib_pyplot, save_figure


METHOD_ORDER = [
    "global_random",
    "biased_svm",
    "knn",
    "nnpu",
    "rocchio",
    "spy",
    "upu",
    "weighted_logistic",
]

STRATEGY_ORDER = [
    "random",
    "topk",
    "score_proportional",
    "peptide_balanced",
    "hla_peptide_balanced",
]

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

STRATEGY_LABELS = {
    "random": "random",
    "topk": "top-k",
    "score_proportional": "score-proportional",
    "peptide_balanced": "peptide-balanced",
    "hla_peptide_balanced": "HLA-peptide-balanced",
}

STRATEGY_COLORS = {
    "random": "#4D68C8",
    "topk": "#B64F46",
    "score_proportional": "#5C7FAA",
    "peptide_balanced": "#5A9494",
    "hla_peptide_balanced": "#D2AA43",
}


@dataclass(frozen=True)
class ModelPlotSpec:
    classifier: str
    display_name: str
    fold_metrics_path: Path


def repo_root() -> Path:
    return REPO_ROOT


def default_specs(base_dir: Path) -> list[ModelPlotSpec]:
    return [
        ModelPlotSpec(
            classifier="logistic",
            display_name="Logistic Regression",
            fold_metrics_path=base_dir
            / "fixed_stage_validation_logistic_cpu_stage10_all29_summary_20260516_230454"
            / "logistic"
            / "fold_metrics.csv",
        ),
        ModelPlotSpec(
            classifier="complement_nb",
            display_name="Complement Naive Bayes",
            fold_metrics_path=base_dir
            / "fixed_stage_validation_complement_nb_cpu_stage10_all29_full_20260517_014314"
            / "complement_nb"
            / "fold_metrics.csv",
        ),
        ModelPlotSpec(
            classifier="random_forest",
            display_name="Random Forest",
            fold_metrics_path=base_dir
            / "fixed_stage_validation_random_forest_cpu_stage10_all29_summary_20260515_105936"
            / "random_forest"
            / "fold_metrics.csv",
        ),
    ]


def make_output_dir(base_dir: Path) -> Path:
    return base_dir / f"stage10_test_mcc_distributions_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def required_columns() -> set[str]:
    return {"strategy_name", "pu_method", "sampling_strategy", "classifier", "fixed_stage", "fold_id", "mcc"}


def dataset_sort_key(row: pd.Series) -> tuple[int, int]:
    strategy = str(row["sampling_strategy"])
    method = str(row["pu_method"])
    strategy_index = STRATEGY_ORDER.index(strategy)
    method_index = METHOD_ORDER.index(method)
    return strategy_index, method_index


def dataset_label(row: pd.Series) -> str:
    strategy = str(row["sampling_strategy"])
    method = str(row["pu_method"])
    if strategy == "random":
        return "global random"
    return f"{METHOD_LABELS[method]} | {STRATEGY_LABELS[strategy]}"


def load_stage10_fold_metrics(spec: ModelPlotSpec) -> pd.DataFrame:
    path = spec.fold_metrics_path
    if not path.exists():
        raise FileNotFoundError(f"Fold-metrics file does not exist: {path}")

    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing_columns = sorted(required_columns() - set(frame.columns))
    if missing_columns:
        raise ValueError(f"{path} is missing required columns: {missing_columns}")

    filtered = frame.loc[
        (frame["classifier"] == spec.classifier)
        & (pd.to_numeric(frame["fixed_stage"], errors="coerce") == 10)
    ].copy()
    if filtered.empty:
        raise ValueError(f"No fixed_stage=10 rows found for classifier '{spec.classifier}' in {path}")

    filtered["mcc"] = pd.to_numeric(filtered["mcc"], errors="coerce")
    filtered["fold_id"] = pd.to_numeric(filtered["fold_id"], errors="coerce")
    filtered = filtered.dropna(subset=["mcc", "fold_id"]).copy()

    dataset_count = int(filtered["strategy_name"].nunique())
    if dataset_count != 29:
        raise ValueError(
            f"Expected 29 unique datasets for classifier '{spec.classifier}', found {dataset_count} in {path}"
        )

    fold_counts = filtered.groupby("strategy_name")["fold_id"].nunique()
    invalid_fold_counts = fold_counts[fold_counts != 5]
    if not invalid_fold_counts.empty:
        raise ValueError(
            f"Each dataset should have 5 folds for classifier '{spec.classifier}', "
            f"but these datasets do not: {invalid_fold_counts.to_dict()}"
        )

    dataset_meta = (
        filtered[["strategy_name", "pu_method", "sampling_strategy"]]
        .drop_duplicates()
        .sort_values(
            by=["sampling_strategy", "pu_method"],
            key=lambda column: column.map(
                lambda value: STRATEGY_ORDER.index(value) if column.name == "sampling_strategy" else METHOD_ORDER.index(value)
            ),
        )
    )
    ordered_names = dataset_meta["strategy_name"].tolist()
    filtered["strategy_name"] = pd.Categorical(filtered["strategy_name"], categories=ordered_names, ordered=True)
    filtered["dataset_label"] = filtered.apply(dataset_label, axis=1)
    return filtered.sort_values(["strategy_name", "fold_id"]).reset_index(drop=True)


def strategy_spans(dataset_meta: pd.DataFrame) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    start = 0
    for strategy in STRATEGY_ORDER:
        count = int((dataset_meta["sampling_strategy"] == strategy).sum())
        if count == 0:
            continue
        spans.append(
            {
                "strategy": strategy,
                "label": STRATEGY_LABELS[strategy],
                "start": start,
                "end": start + count - 1,
                "count": count,
            }
        )
        start += count
    return spans


def render_plot(spec: ModelPlotSpec, frame: pd.DataFrame, output_path: Path) -> dict[str, Any]:
    plt = load_matplotlib_pyplot()
    configure_plot_fonts(plt)

    dataset_meta = (
        frame[["strategy_name", "dataset_label", "pu_method", "sampling_strategy"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    spans = strategy_spans(dataset_meta)
    labels = dataset_meta["dataset_label"].tolist()
    positions = np.arange(1, len(labels) + 1, dtype=float)
    values_by_dataset = [
        frame.loc[frame["strategy_name"] == dataset_name, "mcc"].to_numpy(dtype=float)
        for dataset_name in dataset_meta["strategy_name"].tolist()
    ]
    colors = [STRATEGY_COLORS[strategy] for strategy in dataset_meta["sampling_strategy"].tolist()]

    fig_height = max(9.5, 0.38 * len(labels) + 2.8)
    fig, ax = plt.subplots(figsize=(14.5, fig_height))
    fig.patch.set_facecolor("#FAF8F2")
    ax.set_facecolor("#FFFDFC")

    box = ax.boxplot(
        values_by_dataset,
        vert=False,
        positions=positions.tolist(),
        widths=0.65,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#222222", "linewidth": 1.8},
        whiskerprops={"color": "#666666", "linewidth": 1.3},
        capprops={"color": "#666666", "linewidth": 1.3},
        boxprops={"linewidth": 1.4},
    )

    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.34)
        patch.set_edgecolor(color)

    rng = np.random.default_rng(20260518)
    for position, y_values, color in zip(positions, values_by_dataset, colors):
        y_jitter = rng.uniform(position - 0.16, position + 0.16, size=len(y_values))
        ax.scatter(
            y_values,
            y_jitter,
            s=42,
            color=color,
            alpha=0.9,
            edgecolors="white",
            linewidths=0.7,
            zorder=3,
        )

    for span in spans:
        ax.axhline(span["end"] + 1.5, color="#D6D3D1", linewidth=1.0, linestyle=":", zorder=0)
        midpoint = (span["start"] + span["end"]) / 2 + 1
        ax.text(
            1.002,
            midpoint,
            span["label"],
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="center",
            fontsize=10.5,
            fontweight="bold",
            color="#374151",
        )

    random_values = frame.loc[frame["sampling_strategy"] == "random", "mcc"].to_numpy(dtype=float)
    baseline_median = float(np.median(random_values))
    ax.axvline(baseline_median, color="#6F8DFF", linewidth=1.5, linestyle=(0, (5, 4)), zorder=1)
    ax.text(
        baseline_median + 0.002,
        0.4,
        f"random median = {baseline_median:.3f}",
        fontsize=10.5,
        color="#4F74DD",
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    ax.set_yticks(positions.tolist())
    ax.set_yticklabels(labels, fontsize=9.6)
    ax.set_xlabel("Test MCC", fontsize=12)
    ax.set_ylabel("Dataset", fontsize=12)
    ax.set_title(
        f"Stage 10 Test MCC Across 29 Datasets ({spec.display_name})",
        fontsize=15,
        fontweight="bold",
        pad=14,
    )
    ax.grid(axis="x", alpha=0.22, linestyle=":", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D1D5DB")
    ax.spines["bottom"].set_color("#D1D5DB")
    ax.set_xlim(float(frame["mcc"].min()) - 0.02, min(1.002, float(frame["mcc"].max()) + 0.01))
    ax.invert_yaxis()

    fig.text(
        0.5,
        0.012,
        "Each box shows the 5-fold test MCC distribution for one dataset at fixed stage 10; points are individual folds.",
        ha="center",
        va="bottom",
        fontsize=10,
        color="#404040",
    )
    fig.tight_layout(rect=(0.05, 0.03, 0.97, 0.97))
    save_figure(plt, fig, output_path)

    summary = (
        frame.groupby(["strategy_name", "dataset_label", "sampling_strategy"], observed=True)
        .agg(
            fold_count=("mcc", "count"),
            test_mcc_median=("mcc", "median"),
            test_mcc_min=("mcc", "min"),
            test_mcc_max=("mcc", "max"),
        )
        .reset_index()
        .sort_values("strategy_name")
    )
    return {
        "classifier": spec.classifier,
        "display_name": spec.display_name,
        "output_path": str(output_path),
        "dataset_count": int(summary.shape[0]),
        "folds_per_dataset": 5,
        "random_baseline_median": baseline_median,
        "dataset_preview": summary.to_dict(orient="records"),
    }


def main() -> None:
    base_dir = repo_root() / "dataset_level_validation_outputs"
    output_dir = make_output_dir(base_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    specs = default_specs(base_dir)
    manifest_figures: list[dict[str, Any]] = []

    for spec in specs:
        frame = load_stage10_fold_metrics(spec)
        output_path = output_dir / f"stage10_test_mcc_{spec.classifier}.png"
        manifest_figures.append(render_plot(spec, frame, output_path))

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "output_dir": str(output_dir),
        "stage": 10,
        "metric": "test_mcc",
        "notes": {
            "aggregation": "No dataset-level mean bars are used in the figure. Each dataset shows its 5 fold-level test MCC values.",
            "dataset_order": (
                "random first, then top-k, score-proportional, peptide-balanced, and HLA-peptide-balanced; "
                "within each strategy the method order is global_random, biased_svm, knn, nnpu, rocchio, spy, upu, weighted_logistic"
            ),
        },
        "source_files": {spec.classifier: str(spec.fold_metrics_path) for spec in specs},
        "figures": manifest_figures,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
