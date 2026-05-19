"""Shared helpers for manuscript-ready PU data distribution figures."""

from __future__ import annotations

import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rn_screener.validation import (
    configure_plot_fonts,
    infer_cdr3b_column,
    infer_hla_column,
    infer_peptide_column,
    load_matplotlib_pyplot,
    normalize_hla_series,
    normalize_sequence_series,
)


DEFAULT_POSITIVE_PATH = Path("data/positive_stats_output1/positive_cleaned_mouse_MHC_removed.csv")
DEFAULT_CANDIDATE_NEGATIVE_PATH = Path("data/omics_neg_with_HLA_peptide.csv")
DEFAULT_RN_PATH = Path("rn_sampling_strategies_50k_29/nnpu_peptide_balanced_reliable_negatives.csv")
DEFAULT_OUTPUT_BASE = Path("figure_validation")


def require_file(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(resolved)
    return resolved


def make_timestamped_output_dir(prefix: str, requested: Path | None) -> Path:
    if requested is not None:
        requested.mkdir(parents=True, exist_ok=True)
        return requested
    output_dir = DEFAULT_OUTPUT_BASE / f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def read_header(path: Path) -> list[str]:
    frame = pd.read_csv(path, nrows=0, encoding="utf-8-sig")
    return frame.columns.tolist()


@dataclass(frozen=True)
class ColumnSelection:
    cdr3b: str
    peptide: str
    hla: str | None
    confidence: str | None = None


def infer_columns(path: Path, confidence_column: str | None = None) -> ColumnSelection:
    columns = read_header(path)
    cdr3b = infer_cdr3b_column(columns, None, path)
    peptide = infer_peptide_column(columns, None, path)
    hla = infer_hla_column(columns, None, path)
    confidence = None
    if confidence_column is not None:
        if confidence_column not in columns:
            raise ValueError(f"{path} is missing requested confidence column: {confidence_column}")
        confidence = confidence_column
    return ColumnSelection(cdr3b=cdr3b, peptide=peptide, hla=hla, confidence=confidence)


@dataclass
class DatasetSummary:
    label: str
    sample_count: int
    unique_hla: int
    unique_peptide: int
    unique_hla_peptide: int
    hla_counts: dict[str, int]
    peptide_counts: dict[str, int]
    hla_peptide_counts: dict[str, int]
    cdr3b_length_counts: dict[int, int]
    confidence_values: list[float] | None = None

    def counts_for_lengths(self) -> list[int]:
        return expand_count_dict(self.cdr3b_length_counts)

    def hla_peptide_rank_counts(self) -> list[int]:
        return sorted(self.hla_peptide_counts.values(), reverse=True)

    def confidence_array(self) -> np.ndarray:
        if self.confidence_values is None:
            return np.asarray([], dtype=float)
        return np.asarray(self.confidence_values, dtype=float)

    def to_manifest_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.confidence_values is not None:
            payload["confidence_summary"] = summarize_numeric_list(self.confidence_values)
        payload["cdr3b_length_summary"] = summarize_count_dict(self.cdr3b_length_counts)
        payload["top_hla_peptide_pairs"] = top_items(self.hla_peptide_counts, limit=10)
        payload["top_peptides"] = top_items(self.peptide_counts, limit=10)
        payload["top_hlas"] = top_items(self.hla_counts, limit=10)
        return payload


def expand_count_dict(counts: dict[int, int]) -> list[int]:
    values: list[int] = []
    for length, count in sorted(counts.items()):
        values.extend([int(length)] * int(count))
    return values


def summarize_numeric_list(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return {}
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "min": float(array.min()),
        "max": float(array.max()),
        "p10": float(np.percentile(array, 10)),
        "p25": float(np.percentile(array, 25)),
        "p75": float(np.percentile(array, 75)),
        "p90": float(np.percentile(array, 90)),
    }


def summarize_count_dict(counts: dict[int, int]) -> dict[str, float]:
    values = expand_count_dict(counts)
    if not values:
        return {}
    array = np.asarray(values, dtype=float)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def top_items(counts: dict[str, int], limit: int) -> list[dict[str, Any]]:
    return [
        {"value": key, "count": int(value)}
        for key, value in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:limit]
    ]


def _counter_to_dict(counter: Counter[Any]) -> dict[Any, int]:
    return {key: int(value) for key, value in counter.items()}


def summarize_dataset(
    path: Path,
    label: str,
    include_confidence: bool = False,
    confidence_column: str = "source_rn_confidence",
    chunksize: int = 200_000,
) -> DatasetSummary:
    resolved = require_file(path)
    columns = infer_columns(resolved, confidence_column if include_confidence else None)
    usecols = [columns.cdr3b, columns.peptide]
    if columns.hla is not None:
        usecols.append(columns.hla)
    if include_confidence and columns.confidence is not None:
        usecols.append(columns.confidence)

    sample_count = 0
    hla_counts: Counter[str] = Counter()
    peptide_counts: Counter[str] = Counter()
    pair_counts: Counter[str] = Counter()
    length_counts: Counter[int] = Counter()
    confidence_values: list[float] = []

    reader = pd.read_csv(resolved, usecols=usecols, encoding="utf-8-sig", chunksize=chunksize)
    for chunk in reader:
        sample_count += int(len(chunk))
        peptide = normalize_sequence_series(chunk[columns.peptide])
        hla = normalize_hla_series(chunk[columns.hla] if columns.hla is not None else None, len(chunk))
        cdr3b = normalize_sequence_series(chunk[columns.cdr3b])
        pair = hla + "|" + peptide

        for value, count in peptide.value_counts(dropna=False).items():
            peptide_counts[str(value)] += int(count)
        for value, count in hla.value_counts(dropna=False).items():
            hla_counts[str(value)] += int(count)
        for value, count in pair.value_counts(dropna=False).items():
            pair_counts[str(value)] += int(count)
        for value, count in cdr3b.str.len().dropna().value_counts().items():
            length = int(value)
            if length <= 0:
                continue
            length_counts[length] += int(count)

        if include_confidence and columns.confidence is not None:
            scores = pd.to_numeric(chunk[columns.confidence], errors="coerce").dropna()
            confidence_values.extend(float(value) for value in scores.to_numpy(dtype=float))

    return DatasetSummary(
        label=label,
        sample_count=sample_count,
        unique_hla=len(hla_counts),
        unique_peptide=len(peptide_counts),
        unique_hla_peptide=len(pair_counts),
        hla_counts=_counter_to_dict(hla_counts),
        peptide_counts=_counter_to_dict(peptide_counts),
        hla_peptide_counts=_counter_to_dict(pair_counts),
        cdr3b_length_counts=_counter_to_dict(length_counts),
        confidence_values=confidence_values or None,
    )


def subset_positive_to_shared_pairs(positive: DatasetSummary, shared_pairs: set[str], label: str) -> DatasetSummary:
    shared_pair_counts = {key: count for key, count in positive.hla_peptide_counts.items() if key in shared_pairs}
    shared_hla_counts: Counter[str] = Counter()
    shared_peptide_counts: Counter[str] = Counter()
    for key, count in shared_pair_counts.items():
        hla, peptide = key.split("|", maxsplit=1)
        shared_hla_counts[hla] += int(count)
        shared_peptide_counts[peptide] += int(count)
    sample_count = int(sum(shared_pair_counts.values()))
    return DatasetSummary(
        label=label,
        sample_count=sample_count,
        unique_hla=len(shared_hla_counts),
        unique_peptide=len(shared_peptide_counts),
        unique_hla_peptide=len(shared_pair_counts),
        hla_counts=_counter_to_dict(shared_hla_counts),
        peptide_counts=_counter_to_dict(shared_peptide_counts),
        hla_peptide_counts=shared_pair_counts,
        cdr3b_length_counts=positive.cdr3b_length_counts.copy(),
        confidence_values=None,
    )


def summarize_positive_lengths_in_shared_space(
    path: Path,
    shared_pairs: set[str],
    label: str,
    chunksize: int = 200_000,
) -> dict[int, int]:
    resolved = require_file(path)
    columns = infer_columns(resolved)
    usecols = [columns.cdr3b, columns.peptide]
    if columns.hla is not None:
        usecols.append(columns.hla)

    length_counts: Counter[int] = Counter()
    reader = pd.read_csv(resolved, usecols=usecols, encoding="utf-8-sig", chunksize=chunksize)
    for chunk in reader:
        peptide = normalize_sequence_series(chunk[columns.peptide])
        hla = normalize_hla_series(chunk[columns.hla] if columns.hla is not None else None, len(chunk))
        cdr3b = normalize_sequence_series(chunk[columns.cdr3b])
        pair = hla + "|" + peptide
        mask = pair.isin(shared_pairs)
        if not bool(mask.any()):
            continue
        lengths = cdr3b.loc[mask].str.len()
        for value, count in lengths.dropna().value_counts().items():
            length = int(value)
            if length <= 0:
                continue
            length_counts[length] += int(count)
    return _counter_to_dict(length_counts)


def attach_length_counts(summary: DatasetSummary, length_counts: dict[int, int]) -> DatasetSummary:
    return DatasetSummary(
        label=summary.label,
        sample_count=summary.sample_count,
        unique_hla=summary.unique_hla,
        unique_peptide=summary.unique_peptide,
        unique_hla_peptide=summary.unique_hla_peptide,
        hla_counts=summary.hla_counts.copy(),
        peptide_counts=summary.peptide_counts.copy(),
        hla_peptide_counts=summary.hla_peptide_counts.copy(),
        cdr3b_length_counts=length_counts.copy(),
        confidence_values=None if summary.confidence_values is None else list(summary.confidence_values),
    )


@dataclass
class FigureBundle:
    png: Path
    pdf: Path

    def to_manifest_dict(self) -> dict[str, str]:
        return {"png": str(self.png), "pdf": str(self.pdf)}


def save_png_and_pdf(fig: Any, stem_path: Path) -> FigureBundle:
    plt = load_matplotlib_pyplot()
    png_path = stem_path.with_suffix(".png")
    pdf_path = stem_path.with_suffix(".pdf")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return FigureBundle(png=png_path, pdf=pdf_path)


def dump_manifest(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def figure_runtime_context() -> tuple[Any, Any]:
    plt = load_matplotlib_pyplot()
    configure_plot_fonts(plt)
    return plt, np
