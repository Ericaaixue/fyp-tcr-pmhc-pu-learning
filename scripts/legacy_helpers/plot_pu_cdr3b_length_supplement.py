"""Render the supplementary CDR3b length distribution figure for PU data analysis."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.pu_figure_common import (
    DEFAULT_CANDIDATE_NEGATIVE_PATH,
    DEFAULT_POSITIVE_PATH,
    DEFAULT_RN_PATH,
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


LENGTH_COLORS = ["#D9A066", "#6C9A8B", "#A84C59"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positive-path", type=Path, default=DEFAULT_POSITIVE_PATH)
    parser.add_argument("--candidate-negative-path", type=Path, default=DEFAULT_CANDIDATE_NEGATIVE_PATH)
    parser.add_argument("--rn-path", type=Path, default=DEFAULT_RN_PATH)
    parser.add_argument("--rn-label", default="Selected RN (nnPU peptide-balanced)")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--figure-stem", default="pu_cdr3b_length_supplement")
    parser.add_argument("--plot-kind", choices=["violin", "box"], default="violin")
    parser.add_argument("--chunksize", type=int, default=200_000)
    return parser.parse_args()


def configure_axis(ax: Any) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#D8DEE8", linewidth=0.9)
    ax.set_axisbelow(True)


def render_violin_plot(ax: Any, labels: list[str], arrays: list[list[int]]) -> None:
    violin = ax.violinplot(arrays, showmeans=False, showextrema=False, showmedians=False, widths=0.85)
    for body, color in zip(violin["bodies"], LENGTH_COLORS):
        body.set_facecolor(color)
        body.set_edgecolor("#334155")
        body.set_alpha(0.68)
    box = ax.boxplot(
        arrays,
        widths=0.22,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#0F172A", "linewidth": 1.7},
        whiskerprops={"color": "#334155", "linewidth": 1.1},
        capprops={"color": "#334155", "linewidth": 1.1},
    )
    for patch, color in zip(box["boxes"], LENGTH_COLORS):
        patch.set_facecolor("#F8FAFC")
        patch.set_edgecolor(color)
        patch.set_linewidth(1.4)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)


def render_box_plot(ax: Any, labels: list[str], arrays: list[list[int]]) -> None:
    box = ax.boxplot(
        arrays,
        widths=0.52,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#0F172A", "linewidth": 1.7},
        whiskerprops={"color": "#334155", "linewidth": 1.1},
        capprops={"color": "#334155", "linewidth": 1.1},
        boxprops={"edgecolor": "#334155", "linewidth": 1.1},
    )
    for patch, color in zip(box["boxes"], LENGTH_COLORS):
        patch.set_facecolor(color)
        patch.set_alpha(0.72)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)


def main() -> None:
    args = parse_args()
    output_dir = make_timestamped_output_dir("pu_cdr3b_length", args.output_dir)

    positive_all = summarize_dataset(args.positive_path, label="Positive", chunksize=args.chunksize)
    candidate = summarize_dataset(args.candidate_negative_path, label="Candidate negative pool", chunksize=args.chunksize)
    rn = summarize_dataset(args.rn_path, label=args.rn_label, chunksize=args.chunksize)

    shared_pairs = set(candidate.hla_peptide_counts)
    positive_shared = subset_positive_to_shared_pairs(positive_all, shared_pairs, label="Positive (shared)")
    positive_shared_lengths = summarize_positive_lengths_in_shared_space(
        args.positive_path,
        shared_pairs,
        label="Positive (shared)",
        chunksize=args.chunksize,
    )
    positive_shared = attach_length_counts(positive_shared, positive_shared_lengths)

    labels = ["Positive (shared)", "Candidate pool", "Selected RN"]
    arrays = [positive_shared.counts_for_lengths(), candidate.counts_for_lengths(), rn.counts_for_lengths()]

    plt, _ = figure_runtime_context()
    fig, ax = plt.subplots(figsize=(9.4, 6.8))
    if args.plot_kind == "violin":
        render_violin_plot(ax, labels, arrays)
    else:
        render_box_plot(ax, labels, arrays)
    configure_axis(ax)
    ax.set_ylabel("CDR3b length")
    ax.set_title("CDR3b length distributions across shared-space positive samples, candidate negatives, and selected RN")

    stats_by_group = {
        label: summarize_numeric_list([float(value) for value in values])
        for label, values in zip(labels, arrays)
    }
    ymax = max(max(values) for values in arrays)
    for index, (label, values) in enumerate(zip(labels, arrays), start=1):
        summary = stats_by_group[label]
        ax.text(
            index,
            ymax + 1.3,
            f"n={len(values):,}\nmedian={summary['median']:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(bottom=min(min(values) for values in arrays) - 0.5, top=ymax + 3.3)

    figure_bundle = save_png_and_pdf(fig, output_dir / args.figure_stem)
    manifest = {
        "figure": figure_bundle.to_manifest_dict(),
        "input_paths": {
            "positive_path": str(Path(args.positive_path).resolve()),
            "candidate_negative_path": str(Path(args.candidate_negative_path).resolve()),
            "rn_path": str(Path(args.rn_path).resolve()),
        },
        "plot_kind": args.plot_kind,
        "shared_space_definition": "Positive (shared) is restricted to HLA-peptide pairs observed in the candidate negative pool.",
        "datasets": {
            "positive_shared": positive_shared.to_manifest_dict(),
            "candidate_pool": candidate.to_manifest_dict(),
            "selected_rn": rn.to_manifest_dict(),
        },
        "length_statistics": stats_by_group,
    }
    dump_manifest(output_dir / f"{args.figure_stem}_manifest.json", manifest)
    print(json.dumps(manifest["figure"], indent=2))


if __name__ == "__main__":
    main()
