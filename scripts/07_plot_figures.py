"""Render the manuscript main 4-panel figure for PU data distribution analysis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from matplotlib.ticker import MaxNLocator

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.legacy_helpers.pu_figure_common import (
    DEFAULT_CANDIDATE_NEGATIVE_PATH,
    DEFAULT_POSITIVE_PATH,
    DEFAULT_RN_PATH,
    DatasetSummary,
    attach_length_counts,
    dump_manifest,
    figure_runtime_context,
    make_timestamped_output_dir,
    save_png_and_pdf,
    subset_positive_to_shared_pairs,
    summarize_dataset,
    summarize_numeric_list,
    summarize_positive_lengths_in_shared_space,
)


COUNT_COLORS = {
    "Positive": "#4C78A8",
    "Candidate negative pool": "#72B7B2",
    "Selected RN": "#E45756",
}

COVERAGE_COLORS = {
    "Positive (all)": "#4C78A8",
    "Positive (shared)": "#A0CBE8",
    "Candidate pool": "#72B7B2",
    "Selected RN": "#E45756",
}

CURVE_COLORS = {
    "Positive (shared)": "#4C78A8",
    "Candidate pool": "#72B7B2",
    "Selected RN": "#E45756",
}


def _hex_to_rgb(color: str) -> tuple[int, int, int]:
    value = color.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def _rgb_to_hex(color: tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*color)


def blend_hex_colors(start: str, end: str, fraction: float) -> str:
    start_rgb = _hex_to_rgb(start)
    end_rgb = _hex_to_rgb(end)
    blended = tuple(
        int(round(start_channel + (end_channel - start_channel) * fraction))
        for start_channel, end_channel in zip(start_rgb, end_rgb)
    )
    return _rgb_to_hex(blended)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positive-path", type=Path, default=DEFAULT_POSITIVE_PATH)
    parser.add_argument("--candidate-negative-path", type=Path, default=DEFAULT_CANDIDATE_NEGATIVE_PATH)
    parser.add_argument("--rn-path", type=Path, default=DEFAULT_RN_PATH)
    parser.add_argument("--rn-label", default="Selected RN (nnPU peptide-balanced)")
    parser.add_argument("--confidence-column", default="source_rn_confidence")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--figure-stem", default="pu_data_distribution_main_figure")
    parser.add_argument("--chunksize", type=int, default=200_000)
    return parser.parse_args()


def add_panel_letter(ax: Any, letter: str) -> None:
    ax.text(
        -0.12,
        1.08,
        letter,
        transform=ax.transAxes,
        fontsize=18,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def configure_common_axis(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_facecolor("#FFFFFF")
    ax.grid(axis="y", color="#D6DEE8", linewidth=0.9)
    ax.set_axisbelow(True)
    ax.spines["left"].set_color("#6B7280")
    ax.spines["bottom"].set_color("#6B7280")


def render_counts_panel(ax: Any, positive: DatasetSummary, candidate: DatasetSummary, rn: DatasetSummary) -> dict[str, Any]:
    categories = ["Positive", "Candidate negative pool", "Selected RN"]
    values = [positive.sample_count, candidate.sample_count, rn.sample_count]
    colors = [COUNT_COLORS[label] for label in categories]
    bars = ax.bar(categories, values, color=colors, width=0.62, edgecolor="#4B5563", linewidth=0.85)
    ax.set_yscale("log")
    ax.set_ylabel("Sample count (log10 scale)")
    ax.set_title("Overall dataset size")
    configure_common_axis(ax)
    selection_rate = rn.sample_count / candidate.sample_count
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.08,
            f"{value:,}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.text(
        0.98,
        0.98,
        f"RN selection rate: {selection_rate:.2%}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=10,
            color="#334155",
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    return {
        "categories": categories,
        "sample_counts": values,
        "rn_selection_rate": selection_rate,
    }


def render_coverage_panel(
    ax: Any,
    positive_all: DatasetSummary,
    positive_shared: DatasetSummary,
    candidate: DatasetSummary,
    rn: DatasetSummary,
) -> dict[str, Any]:
    metric_labels = ["Unique HLA", "Unique peptide", "Unique HLA-peptide pair"]
    groups = [
        ("Positive (all)", positive_all),
        ("Positive (shared)", positive_shared),
        ("Candidate pool", candidate),
        ("Selected RN", rn),
    ]
    metric_values = {
        "Positive (all)": [positive_all.unique_hla, positive_all.unique_peptide, positive_all.unique_hla_peptide],
        "Positive (shared)": [positive_shared.unique_hla, positive_shared.unique_peptide, positive_shared.unique_hla_peptide],
        "Candidate pool": [candidate.unique_hla, candidate.unique_peptide, candidate.unique_hla_peptide],
        "Selected RN": [rn.unique_hla, rn.unique_peptide, rn.unique_hla_peptide],
    }
    x_positions = list(range(len(metric_labels)))
    width = 0.18
    for offset, (label, _) in enumerate(groups):
        bar_positions = [x + (offset - 1.5) * width for x in x_positions]
        values = metric_values[label]
        bars = ax.bar(
            bar_positions,
            values,
            width=width,
            label=label,
            color=COVERAGE_COLORS[label],
            edgecolor="#4B5563",
            linewidth=0.7,
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + max(1, 0.015 * max(values)),
                str(value),
                ha="center",
                va="bottom",
                fontsize=9,
            )
    ax.set_xticks(x_positions)
    ax.set_xticklabels(metric_labels)
    ax.set_ylabel("Count")
    ax.set_title("Coverage across the comparable pMHC space")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    configure_common_axis(ax)
    ax.legend(
        frameon=False,
        fontsize=9,
        loc="upper right",
        bbox_to_anchor=(1.10, 0.995),
        borderaxespad=0.0,
    )
    return {"metric_values": metric_values, "metric_labels": metric_labels}


def render_rank_abundance_panel(
    ax: Any,
    positive_shared: DatasetSummary,
    candidate: DatasetSummary,
    rn: DatasetSummary,
) -> dict[str, Any]:
    line_payload = {
        "Positive (shared)": positive_shared.hla_peptide_rank_counts(),
        "Candidate pool": candidate.hla_peptide_rank_counts(),
        "Selected RN": rn.hla_peptide_rank_counts(),
    }
    for label, counts in line_payload.items():
        x_values = list(range(1, len(counts) + 1))
        ax.plot(
            x_values,
            counts,
            marker="o",
            markersize=4.1,
            linewidth=2.4,
            color=CURVE_COLORS[label],
            label=label,
        )
    ax.set_yscale("log")
    ax.set_xlabel("Rank of HLA-peptide pairs")
    ax.set_ylabel("Samples per pair (log10 scale)")
    ax.set_title("Rank-abundance across shared HLA-peptide pairs")
    ax.set_xlim(left=1)
    configure_common_axis(ax)
    ax.legend(
        frameon=False,
        fontsize=9,
        loc="upper right",
        bbox_to_anchor=(0.98, 0.83),
        borderaxespad=0.0,
    )
    return {"rank_counts": line_payload}


def render_confidence_panel(ax: Any, rn: DatasetSummary) -> dict[str, Any]:
    confidence = rn.confidence_array()
    if confidence.size == 0:
        raise ValueError("Selected RN dataset does not contain confidence values for panel d.")
    bins = 24
    counts, bin_edges, patches = ax.hist(
        confidence,
        bins=bins,
        color="#BFE5E2",
        alpha=0.92,
        edgecolor="#4E8F8A",
        linewidth=0.85,
    )
    bin_count = len(patches)
    for index, patch in enumerate(patches):
        fraction = 0.0 if bin_count <= 1 else index / (bin_count - 1)
        patch.set_facecolor(blend_hex_colors("#DDF3F1", "#3E7C79", fraction))
        patch.set_edgecolor("#4E8F8A")
    summary = summarize_numeric_list(rn.confidence_values or [])
    for value, label, color in [
        (summary["p25"], "Q1", "#7A8797"),
        (summary["median"], "Median", "#2F5D8A"),
        (summary["p75"], "Q3", "#7A8797"),
    ]:
        ax.axvline(value, color=color, linewidth=1.5, linestyle=(0, (4, 3)))
        ax.text(
            value,
            0.86,
            f"{label} = {value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
            rotation=12,
            transform=ax.get_xaxis_transform(),
        )
    ax.set_xlabel("RN confidence score")
    ax.set_ylabel("Selected RN count")
    ax.set_title("Confidence distribution of selected RN samples")
    configure_common_axis(ax)
    ax.text(
        1.12,
        0.98,
        f"n = {confidence.size:,}\nmin = {summary['min']:.3f}\nmax = {summary['max']:.3f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color="#334155",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    return {
        "histogram_bins": bins,
        "bin_edges": [float(edge) for edge in bin_edges],
        "histogram_counts": [int(value) for value in counts],
        "confidence_summary": summary,
    }


def build_figure(
    positive_all: DatasetSummary,
    positive_shared: DatasetSummary,
    candidate: DatasetSummary,
    rn: DatasetSummary,
) -> tuple[Any, dict[str, Any]]:
    plt, _ = figure_runtime_context()
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.8))
    fig.subplots_adjust(hspace=0.28, wspace=0.2)

    panel_a = render_counts_panel(axes[0, 0], positive_all, candidate, rn)
    panel_b = render_coverage_panel(axes[0, 1], positive_all, positive_shared, candidate, rn)
    panel_c = render_rank_abundance_panel(axes[1, 0], positive_shared, candidate, rn)
    panel_d = render_confidence_panel(axes[1, 1], rn)

    for letter, ax in zip(["a", "b", "c", "d"], axes.flatten()):
        add_panel_letter(ax, letter)

    fig.suptitle(
        "Distributional characteristics of positive samples, candidate negatives, and selected reliable negatives",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )
    return fig, {"panel_a": panel_a, "panel_b": panel_b, "panel_c": panel_c, "panel_d": panel_d}


def main() -> None:
    args = parse_args()
    output_dir = make_timestamped_output_dir("pu_manuscript_figures", args.output_dir)

    positive_all = summarize_dataset(args.positive_path, label="Positive", chunksize=args.chunksize)
    candidate = summarize_dataset(args.candidate_negative_path, label="Candidate negative pool", chunksize=args.chunksize)
    rn = summarize_dataset(
        args.rn_path,
        label=args.rn_label,
        include_confidence=True,
        confidence_column=args.confidence_column,
        chunksize=args.chunksize,
    )

    shared_pairs = set(candidate.hla_peptide_counts)
    positive_shared = subset_positive_to_shared_pairs(positive_all, shared_pairs, label="Positive (shared)")
    positive_shared_lengths = summarize_positive_lengths_in_shared_space(
        args.positive_path,
        shared_pairs,
        label="Positive (shared)",
        chunksize=args.chunksize,
    )
    positive_shared = attach_length_counts(positive_shared, positive_shared_lengths)

    fig, panel_manifest = build_figure(positive_all, positive_shared, candidate, rn)
    figure_bundle = save_png_and_pdf(fig, output_dir / args.figure_stem)

    manifest = {
        "figure": figure_bundle.to_manifest_dict(),
        "input_paths": {
            "positive_path": str(Path(args.positive_path).resolve()),
            "candidate_negative_path": str(Path(args.candidate_negative_path).resolve()),
            "rn_path": str(Path(args.rn_path).resolve()),
        },
        "shared_space_definition": "Positive (shared) is restricted to HLA-peptide pairs observed in the candidate negative pool.",
        "datasets": {
            "positive_all": positive_all.to_manifest_dict(),
            "positive_shared": positive_shared.to_manifest_dict(),
            "candidate_pool": candidate.to_manifest_dict(),
            "selected_rn": rn.to_manifest_dict(),
        },
        "panels": panel_manifest,
    }
    dump_manifest(output_dir / f"{args.figure_stem}_manifest.json", manifest)
    print(json.dumps(manifest["figure"], indent=2))


if __name__ == "__main__":
    main()
