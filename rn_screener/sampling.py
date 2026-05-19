"""Construct the 29 reliable-negative benchmark datasets from method outputs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


DEFAULT_METHOD_ORDER = [
    "biased_svm",
    "knn",
    "nnpu",
    "rocchio",
    "spy",
    "upu",
    "weighted_logistic",
]

DEFAULT_STRATEGIES = [
    "random",
    "topk",
    "score_proportional",
    "peptide_balanced",
    "hla_peptide_balanced",
]

PU_GUIDED_STRATEGIES = [
    "topk",
    "score_proportional",
    "peptide_balanced",
    "hla_peptide_balanced",
]


@dataclass(frozen=True)
class MethodOutput:
    """Describe one per-method RN output bundle on disk."""
    method: str
    scores_path: Path
    rn_path: Path
    summary_path: Path | None


@dataclass(frozen=True)
class MetadataProfile:
    """Store counts used for diversity and balance summaries."""
    rows: int
    peptide_counts: Counter[str]
    hla_counts: Counter[str]
    hla_peptide_counts: Counter[tuple[str, str]]
    cdr3b_counts: Counter[str]
    cdr3b_length_counts: Counter[int]
    peptide_length_counts: Counter[int]


@dataclass(frozen=True)
class ScoreBundle:
    """Store aligned RN confidence and rank arrays across methods."""
    methods: list[str]
    u_index: np.ndarray
    confidence_by_method: dict[str, np.ndarray]
    rank_by_method: dict[str, np.ndarray]


@dataclass(frozen=True)
class Selection:
    """Store one sampled reliable-negative dataset definition."""
    name: str
    indices: np.ndarray
    params: dict[str, Any]
    method: str | None = None


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for RN sampling strategy generation."""
    parser = argparse.ArgumentParser(description="Sample reliable negatives with alternative RN sampling strategies.")
    parser.add_argument("--rn-output-dir", type=Path, required=True, help="Directory containing per-method RN outputs.")
    parser.add_argument("--metadata", type=Path, required=True, help="Full U metadata CSV.")
    parser.add_argument("--output-dir", type=Path, default=Path("rn_sampling_strategies_50k_29"))
    parser.add_argument("--rn-count", type=int, default=50_000)
    parser.add_argument("--methods", nargs="+", default=None, help="Method names to include. Defaults to discovered methods.")
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=DEFAULT_STRATEGIES,
        default=DEFAULT_STRATEGIES,
        help="Sampling strategies to run.",
    )
    parser.add_argument("--temperature", type=float, default=0.05, help="Temperature for score-proportional sampling.")
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--chunksize", type=int, default=200_000)
    return parser.parse_args()


def discover_method_outputs(rn_output_dir: Path, methods: Iterable[str] | None = None) -> list[MethodOutput]:
    if not rn_output_dir.exists():
        raise FileNotFoundError(rn_output_dir)

    requested = list(methods) if methods is not None else None
    outputs: dict[str, MethodOutput] = {}
    candidates = [rn_output_dir]
    candidates.extend(sorted(path for path in rn_output_dir.iterdir() if path.is_dir()))

    for candidate in candidates:
        scores_path = candidate / "u_scores.csv"
        rn_path = candidate / "reliable_negatives.csv"
        if scores_path.exists() and rn_path.exists():
            method = candidate.name
            if requested is None or method in requested:
                outputs[method] = MethodOutput(
                    method=method,
                    scores_path=scores_path,
                    rn_path=rn_path,
                    summary_path=candidate / "summary.json" if (candidate / "summary.json").exists() else None,
                )

    if requested is not None:
        missing = [method for method in requested if method not in outputs]
        if missing:
            raise ValueError(f"Missing method outputs under {rn_output_dir}: {missing}")
        ordered = requested
    else:
        ordered = [method for method in DEFAULT_METHOD_ORDER if method in outputs]
        ordered.extend(sorted(method for method in outputs if method not in ordered))

    if not ordered:
        raise ValueError(f"No method outputs with u_scores.csv and reliable_negatives.csv were found in {rn_output_dir}.")
    return [outputs[method] for method in ordered]


def _read_method_scores(path: Path) -> pd.DataFrame:
    required = ["u_index", "rn_confidence", "rn_rank"]
    header = pd.read_csv(path, nrows=0, encoding="utf-8-sig")
    missing = [column for column in required if column not in header.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    return pd.read_csv(
        path,
        usecols=required,
        dtype={"u_index": np.int64, "rn_confidence": np.float32, "rn_rank": np.float32},
        encoding="utf-8-sig",
    )


def load_score_bundle(method_outputs: list[MethodOutput]) -> ScoreBundle:
    methods: list[str] = []
    u_index_ref: np.ndarray | None = None
    confidence_by_method: dict[str, np.ndarray] = {}
    rank_by_method: dict[str, np.ndarray] = {}

    for output in method_outputs:
        print(f"Loading scores for {output.method}...")
        scores = _read_method_scores(output.scores_path)
        u_index = scores["u_index"].to_numpy(dtype=np.int64)
        expected = np.arange(len(u_index), dtype=np.int64)
        if not np.array_equal(u_index, expected):
            raise ValueError(f"{output.scores_path} must contain u_index values in row order from 0 to n-1.")
        if u_index_ref is None:
            u_index_ref = u_index
        elif len(u_index_ref) != len(u_index) or not np.array_equal(u_index_ref, u_index):
            raise ValueError(f"{output.scores_path} does not match the u_index order of the first method.")

        confidence_by_method[output.method] = scores["rn_confidence"].to_numpy(dtype=np.float32)
        rank_by_method[output.method] = scores["rn_rank"].to_numpy(dtype=np.float32)
        methods.append(output.method)

    if u_index_ref is None:
        raise ValueError("No method outputs were loaded.")

    return ScoreBundle(
        methods=methods,
        u_index=u_index_ref,
        confidence_by_method=confidence_by_method,
        rank_by_method=rank_by_method,
    )


def stream_metadata_profile(metadata_path: Path, chunksize: int) -> MetadataProfile:
    required = ["peptide", "HLA", "CDR3b"]
    header = pd.read_csv(metadata_path, nrows=0, encoding="utf-8-sig")
    missing = [column for column in required if column not in header.columns]
    if missing:
        raise ValueError(f"{metadata_path} is missing required columns: {missing}")

    peptide_counts: Counter[str] = Counter()
    hla_counts: Counter[str] = Counter()
    hla_peptide_counts: Counter[tuple[str, str]] = Counter()
    cdr3b_counts: Counter[str] = Counter()
    cdr3b_length_counts: Counter[int] = Counter()
    peptide_length_counts: Counter[int] = Counter()
    rows = 0

    for chunk in pd.read_csv(metadata_path, usecols=required, chunksize=chunksize, encoding="utf-8-sig"):
        rows += len(chunk)
        peptide = chunk["peptide"].astype("string").fillna("missing")
        hla = chunk["HLA"].astype("string").fillna("missing")
        cdr3b = chunk["CDR3b"].astype("string").fillna("")
        peptide_values = [str(value) for value in peptide]
        hla_values = [str(value) for value in hla]
        peptide_counts.update(peptide_values)
        hla_counts.update(hla_values)
        hla_peptide_counts.update(zip(hla_values, peptide_values))
        cdr3b_counts.update(str(value) for value in cdr3b)
        cdr3b_length_counts.update(int(value) for value in cdr3b.str.len())
        peptide_length_counts.update(int(value) for value in peptide.str.len())

    return MetadataProfile(
        rows=rows,
        peptide_counts=peptide_counts,
        hla_counts=hla_counts,
        hla_peptide_counts=hla_peptide_counts,
        cdr3b_counts=cdr3b_counts,
        cdr3b_length_counts=cdr3b_length_counts,
        peptide_length_counts=peptide_length_counts,
    )


def load_metadata_rows(metadata_path: Path, indices: np.ndarray, chunksize: int) -> pd.DataFrame:
    order = {int(index): position for position, index in enumerate(indices)}
    selected = set(order)
    frames: list[pd.DataFrame] = []
    offset = 0
    found = 0
    for chunk in pd.read_csv(metadata_path, chunksize=chunksize, encoding="utf-8-sig"):
        positions = np.arange(offset, offset + len(chunk), dtype=np.int64)
        mask = np.fromiter((int(position) in selected for position in positions), dtype=bool, count=len(positions))
        if mask.any():
            rows = chunk.iloc[np.flatnonzero(mask)].copy()
            rows.insert(0, "__u_index", positions[mask])
            frames.append(rows)
            found += len(rows)
        offset += len(chunk)
        if found == len(indices):
            break
    if not frames:
        raise ValueError(f"No selected metadata rows were found in {metadata_path}.")
    metadata = pd.concat(frames, ignore_index=True)
    metadata["__order"] = metadata["__u_index"].map(order)
    if metadata["__order"].isna().any() or len(metadata) != len(indices):
        raise ValueError("Could not recover all selected metadata rows.")
    return metadata.sort_values("__order").drop(columns=["__order", "__u_index"]).reset_index(drop=True)


def _validate_rn_count(total_rows: int, rn_count: int) -> None:
    if rn_count <= 0:
        raise ValueError("rn_count must be positive.")
    if rn_count > total_rows:
        raise ValueError("rn_count cannot exceed the number of unlabeled rows.")


def _method_confidence(bundle: ScoreBundle, method: str) -> np.ndarray:
    if method not in bundle.confidence_by_method:
        raise ValueError(f"Unknown method '{method}'. Available methods: {bundle.methods}")
    return bundle.confidence_by_method[method]


def _balanced_quotas(group_counts: Counter[Any], rn_count: int, group_label: str) -> dict[Any, int]:
    groups = sorted(group_counts, key=str)
    if not groups:
        raise ValueError(f"No {group_label} values were found in metadata.")
    base = rn_count // len(groups)
    remainder = rn_count % len(groups)
    return {group: base + (1 if position < remainder else 0) for position, group in enumerate(groups)}


def _trim_candidates(frame: pd.DataFrame, quota: int) -> pd.DataFrame:
    return frame.sort_values(["__score", "__u_index"], ascending=[False, True], kind="mergesort").head(quota)


def _backfill_selection(
    selected: pd.DataFrame,
    bundle: ScoreBundle,
    method: str,
    rn_count: int,
) -> tuple[pd.DataFrame, int]:
    if len(selected) >= rn_count:
        trimmed = selected.sort_values(["__score", "__u_index"], ascending=[False, True], kind="mergesort").head(rn_count)
        return trimmed, 0

    confidence = _method_confidence(bundle, method)
    selected_indices = set(int(index) for index in selected["__u_index"].to_numpy(dtype=np.int64))
    order = np.lexsort((bundle.u_index, -confidence))
    backfill_rows: list[dict[str, float | int]] = []
    for index in bundle.u_index[order]:
        index_int = int(index)
        if index_int in selected_indices:
            continue
        backfill_rows.append({"__u_index": index_int, "__score": float(confidence[index_int])})
        selected_indices.add(index_int)
        if len(selected) + len(backfill_rows) == rn_count:
            break

    if len(selected) + len(backfill_rows) != rn_count:
        raise ValueError(f"Could not fill {rn_count} rows for {method}.")

    backfill = pd.DataFrame(backfill_rows)
    combined = pd.concat([selected, backfill], ignore_index=True)
    combined = combined.sort_values(["__score", "__u_index"], ascending=[False, True], kind="mergesort")
    return combined, len(backfill_rows)


def _group_key(value: Any, column_count: int) -> Any:
    if column_count == 1:
        if isinstance(value, tuple):
            return str(value[0])
        return str(value)
    if isinstance(value, tuple):
        return tuple(str(part) for part in value)
    return (str(value),)


def _select_group_balanced(
    metadata_path: Path,
    bundle: ScoreBundle,
    method: str,
    rn_count: int,
    chunksize: int,
    group_columns: list[str],
    group_counts: Counter[Any],
    strategy_name: str,
    group_label: str,
) -> Selection:
    _validate_rn_count(len(bundle.u_index), rn_count)
    confidence = _method_confidence(bundle, method)
    quotas = _balanced_quotas(group_counts, rn_count, group_label)
    candidates: dict[Any, pd.DataFrame] = {}
    offset = 0

    for chunk in pd.read_csv(metadata_path, usecols=group_columns, chunksize=chunksize, encoding="utf-8-sig"):
        size = len(chunk)
        temp = chunk.copy()
        for column in group_columns:
            temp[column] = temp[column].astype("string").fillna("missing").astype(str)
        temp["__u_index"] = np.arange(offset, offset + size, dtype=np.int64)
        temp["__score"] = confidence[offset : offset + size]
        for raw_key, group in temp.groupby(group_columns, sort=False):
            key = _group_key(raw_key, len(group_columns))
            quota = quotas.get(key, 0)
            if quota <= 0:
                continue
            top = _trim_candidates(group[["__u_index", "__score"]], quota)
            if key in candidates:
                top = _trim_candidates(pd.concat([candidates[key], top], ignore_index=True), quota)
            candidates[key] = top
        offset += size

    selected_frames: list[pd.DataFrame] = []
    shortfalls: dict[str, int] = {}
    for key in sorted(quotas, key=str):
        quota = quotas[key]
        if quota <= 0:
            continue
        frame = candidates.get(key)
        if frame is None:
            shortfalls[str(key)] = quota
            continue
        if len(frame) < quota:
            shortfalls[str(key)] = quota - len(frame)
        selected_frames.append(frame)

    if selected_frames:
        selected = pd.concat(selected_frames, ignore_index=True)
    else:
        selected = pd.DataFrame({"__u_index": [], "__score": []})
    selected, backfill_rows = _backfill_selection(selected, bundle, method, rn_count)
    indices = selected["__u_index"].to_numpy(dtype=np.int64)
    if len(indices) != rn_count:
        raise ValueError(f"Expected {rn_count} {strategy_name} rows, found {len(indices)}.")
    return Selection(
        name=strategy_name,
        indices=indices,
        params={
            "rule": f"equal {group_label} quotas, ranked within group by method RN confidence",
            "method": method,
            "rn_count": int(rn_count),
            "group_count": int(len(quotas)),
            "group_columns": group_columns,
            "quota_min": int(min(quotas.values())),
            "quota_max": int(max(quotas.values())),
            "shortfalls": shortfalls,
            "backfill_rows": int(backfill_rows),
        },
        method=method,
    )


def select_topk(bundle: ScoreBundle, method: str, rn_count: int) -> Selection:
    _validate_rn_count(len(bundle.u_index), rn_count)
    confidence = _method_confidence(bundle, method)
    order = np.lexsort((bundle.u_index, -confidence))
    indices = bundle.u_index[order[:rn_count]].astype(np.int64)
    return Selection(
        name="topk",
        indices=indices,
        params={
            "rule": "method RN confidence descending, then u_index ascending",
            "method": method,
            "rn_count": int(rn_count),
        },
        method=method,
    )


def select_peptide_balanced(
    metadata_path: Path,
    bundle: ScoreBundle,
    profile: MetadataProfile,
    method: str,
    rn_count: int,
    chunksize: int,
) -> Selection:
    return _select_group_balanced(
        metadata_path=metadata_path,
        bundle=bundle,
        method=method,
        rn_count=rn_count,
        chunksize=chunksize,
        group_columns=["peptide"],
        group_counts=profile.peptide_counts,
        strategy_name="peptide_balanced",
        group_label="peptide",
    )


def select_hla_peptide_balanced(
    metadata_path: Path,
    bundle: ScoreBundle,
    profile: MetadataProfile,
    method: str,
    rn_count: int,
    chunksize: int,
) -> Selection:
    return _select_group_balanced(
        metadata_path=metadata_path,
        bundle=bundle,
        method=method,
        rn_count=rn_count,
        chunksize=chunksize,
        group_columns=["HLA", "peptide"],
        group_counts=profile.hla_peptide_counts,
        strategy_name="hla_peptide_balanced",
        group_label="HLA/peptide",
    )


def select_score_proportional(
    bundle: ScoreBundle,
    method: str,
    rn_count: int,
    temperature: float,
    random_seed: int,
) -> Selection:
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    _validate_rn_count(len(bundle.u_index), rn_count)

    reliability = _method_confidence(bundle, method).astype(np.float64)
    weights = np.exp((reliability - float(np.max(reliability))) / temperature)
    total_weight = float(np.sum(weights))
    if not np.isfinite(total_weight) or total_weight <= 0:
        raise ValueError("Score-proportional sampling produced invalid weights.")

    rng = np.random.default_rng(random_seed)
    positions = rng.choice(len(bundle.u_index), size=rn_count, replace=False, p=weights / total_weight)
    selected = bundle.u_index[positions]
    order = np.lexsort((selected, -reliability[selected]))
    return Selection(
        name="score_proportional",
        indices=selected[order].astype(np.int64),
        params={
            "rule": "weighted random sampling without replacement from method RN confidence",
            "method": method,
            "rn_count": int(rn_count),
            "temperature": float(temperature),
            "random_seed": int(random_seed),
        },
        method=method,
    )


def select_random(bundle: ScoreBundle, rn_count: int, random_seed: int) -> Selection:
    _validate_rn_count(len(bundle.u_index), rn_count)

    rng = np.random.default_rng(random_seed)
    positions = rng.choice(len(bundle.u_index), size=rn_count, replace=False)
    selected = np.sort(bundle.u_index[positions])
    return Selection(
        name="random",
        indices=selected.astype(np.int64),
        params={
            "rule": "uniform random sampling without replacement from all unlabeled rows",
            "rn_count": int(rn_count),
            "random_seed": int(random_seed),
        },
    )


def _entropy(counter: Counter[Any]) -> float:
    total = sum(counter.values())
    if total <= 0 or len(counter) <= 1:
        return 0.0
    probabilities = np.array([count / total for count in counter.values() if count > 0], dtype=np.float64)
    return float(-np.sum(probabilities * np.log2(probabilities)))


def _normalized_entropy(counter: Counter[Any]) -> float:
    if len(counter) <= 1:
        return 0.0
    return _entropy(counter) / float(np.log2(len(counter)))


def _jensen_shannon_divergence(selected: Counter[Any], baseline: Counter[Any]) -> float:
    keys = sorted(set(selected) | set(baseline), key=str)
    selected_total = sum(selected.values())
    baseline_total = sum(baseline.values())
    if selected_total <= 0 or baseline_total <= 0:
        return 0.0
    p = np.array([selected.get(key, 0) / selected_total for key in keys], dtype=np.float64)
    q = np.array([baseline.get(key, 0) / baseline_total for key in keys], dtype=np.float64)
    m = 0.5 * (p + q)

    def kl(left: np.ndarray, right: np.ndarray) -> float:
        mask = left > 0
        return float(np.sum(left[mask] * np.log2(left[mask] / right[mask])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def _length_stats(values: pd.Series) -> dict[str, float | int | None]:
    if values.empty:
        return {"mean": None, "median": None, "min": None, "max": None}
    numeric = values.to_numpy(dtype=np.float64)
    return {
        "mean": float(np.mean(numeric)),
        "median": float(np.median(numeric)),
        "min": int(np.min(numeric)),
        "max": int(np.max(numeric)),
    }


def _numeric_stats(values: pd.Series) -> dict[str, float | None]:
    numeric = values.dropna().to_numpy(dtype=np.float64)
    if numeric.size == 0:
        return {"mean": None, "median": None, "min": None, "max": None}
    return {
        "mean": float(np.mean(numeric)),
        "median": float(np.median(numeric)),
        "min": float(np.min(numeric)),
        "max": float(np.max(numeric)),
    }


def selection_stem(selection: Selection) -> str:
    if selection.method is None:
        return selection.name
    return f"{selection.method}_{selection.name}"


def build_selection_table(bundle: ScoreBundle, metadata: pd.DataFrame, selection: Selection) -> pd.DataFrame:
    indices = selection.indices
    audit = pd.DataFrame(
        {
            "u_index": indices,
            "dataset": selection_stem(selection),
            "sampling_strategy": selection.name,
            "source_method": selection.method if selection.method is not None else "global_random",
        }
    )
    if selection.method is None:
        audit["source_rn_confidence"] = np.nan
        audit["source_rn_rank"] = np.nan
    else:
        audit["source_rn_confidence"] = bundle.confidence_by_method[selection.method][indices].astype(float)
        audit["source_rn_rank"] = bundle.rank_by_method[selection.method][indices].astype(float)

    for method in bundle.methods:
        audit[f"{method}_rn_confidence"] = bundle.confidence_by_method[method][indices].astype(float)
        audit[f"{method}_rn_rank"] = bundle.rank_by_method[method][indices].astype(float)

    return pd.concat([metadata.reset_index(drop=True), audit], axis=1)


def summarize_selection(table: pd.DataFrame, profile: MetadataProfile) -> dict[str, Any]:
    rows = int(len(table))
    peptide_counts = Counter(str(value) for value in table["peptide"].astype("string").fillna("missing"))
    hla_counts = Counter(str(value) for value in table["HLA"].astype("string").fillna("missing"))
    hla_peptide_counts = Counter(
        zip(
            (str(value) for value in table["HLA"].astype("string").fillna("missing")),
            (str(value) for value in table["peptide"].astype("string").fillna("missing")),
        )
    )
    cdr3b_values = table["CDR3b"].astype("string").fillna("")
    cdr3b_counts = Counter(str(value) for value in cdr3b_values)
    cdr3b_lengths = cdr3b_values.str.len()
    peptide_lengths = table["peptide"].astype("string").fillna("missing").str.len()

    max_peptide_count = max(peptide_counts.values()) if peptide_counts else 0
    max_hla_count = max(hla_counts.values()) if hla_counts else 0
    max_hla_peptide_count = max(hla_peptide_counts.values()) if hla_peptide_counts else 0
    return {
        "selected_rows": rows,
        "source_rn_confidence": _numeric_stats(table["source_rn_confidence"]),
        "peptide": {
            "unique": int(len(peptide_counts)),
            "max_share": float(max_peptide_count / rows) if rows else 0.0,
            "entropy": _entropy(peptide_counts),
            "normalized_entropy": _normalized_entropy(peptide_counts),
            "jsd_vs_full_u": _jensen_shannon_divergence(peptide_counts, profile.peptide_counts),
            "top": [
                {"value": value, "count": int(count), "share": float(count / rows)}
                for value, count in peptide_counts.most_common(10)
            ],
        },
        "HLA": {
            "unique": int(len(hla_counts)),
            "max_share": float(max_hla_count / rows) if rows else 0.0,
            "entropy": _entropy(hla_counts),
            "normalized_entropy": _normalized_entropy(hla_counts),
            "jsd_vs_full_u": _jensen_shannon_divergence(hla_counts, profile.hla_counts),
            "top": [
                {"value": value, "count": int(count), "share": float(count / rows)}
                for value, count in hla_counts.most_common(10)
            ],
        },
        "HLA_peptide": {
            "unique": int(len(hla_peptide_counts)),
            "max_share": float(max_hla_peptide_count / rows) if rows else 0.0,
            "entropy": _entropy(hla_peptide_counts),
            "normalized_entropy": _normalized_entropy(hla_peptide_counts),
            "jsd_vs_full_u": _jensen_shannon_divergence(hla_peptide_counts, profile.hla_peptide_counts),
            "top": [
                {"value": f"{value[0]}|{value[1]}", "count": int(count), "share": float(count / rows)}
                for value, count in hla_peptide_counts.most_common(10)
            ],
        },
        "CDR3b": {
            "unique": int(len(cdr3b_counts)),
            "duplicate_rate": float(1.0 - len(cdr3b_counts) / rows) if rows else 0.0,
            "length": _length_stats(cdr3b_lengths),
            "length_jsd_vs_full_u": _jensen_shannon_divergence(Counter(int(value) for value in cdr3b_lengths), profile.cdr3b_length_counts),
        },
        "peptide_length": {
            "length": _length_stats(peptide_lengths),
            "length_jsd_vs_full_u": _jensen_shannon_divergence(Counter(int(value) for value in peptide_lengths), profile.peptide_length_counts),
        },
    }


def flatten_strategy_summary(dataset: str, selection: Selection, summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "source_method": selection.method if selection.method is not None else "global_random",
        "strategy": selection.name,
        "selected_rows": summary["selected_rows"],
        "source_confidence_mean": summary["source_rn_confidence"]["mean"],
        "source_confidence_median": summary["source_rn_confidence"]["median"],
        "source_confidence_min": summary["source_rn_confidence"]["min"],
        "source_confidence_max": summary["source_rn_confidence"]["max"],
        "unique_peptide": summary["peptide"]["unique"],
        "max_peptide_share": summary["peptide"]["max_share"],
        "peptide_entropy_norm": summary["peptide"]["normalized_entropy"],
        "peptide_jsd_vs_full_u": summary["peptide"]["jsd_vs_full_u"],
        "unique_HLA": summary["HLA"]["unique"],
        "max_HLA_share": summary["HLA"]["max_share"],
        "HLA_entropy_norm": summary["HLA"]["normalized_entropy"],
        "HLA_jsd_vs_full_u": summary["HLA"]["jsd_vs_full_u"],
        "unique_HLA_peptide": summary["HLA_peptide"]["unique"],
        "max_HLA_peptide_share": summary["HLA_peptide"]["max_share"],
        "HLA_peptide_entropy_norm": summary["HLA_peptide"]["normalized_entropy"],
        "HLA_peptide_jsd_vs_full_u": summary["HLA_peptide"]["jsd_vs_full_u"],
        "unique_CDR3b": summary["CDR3b"]["unique"],
        "CDR3b_duplicate_rate": summary["CDR3b"]["duplicate_rate"],
        "CDR3b_length_median": summary["CDR3b"]["length"]["median"],
        "CDR3b_length_jsd_vs_full_u": summary["CDR3b"]["length_jsd_vs_full_u"],
    }


def run_sampling_experiment(
    rn_output_dir: Path,
    metadata_path: Path,
    output_dir: Path,
    rn_count: int = 50_000,
    methods: Iterable[str] | None = None,
    strategies: Iterable[str] = DEFAULT_STRATEGIES,
    temperature: float = 0.05,
    random_seed: int = 42,
    chunksize: int = 200_000,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    method_outputs = discover_method_outputs(rn_output_dir, methods)
    print("Profiling full metadata...")
    profile = stream_metadata_profile(metadata_path, chunksize)
    bundle = load_score_bundle(method_outputs)
    if profile.rows != len(bundle.u_index):
        raise ValueError(f"Metadata rows ({profile.rows}) do not match score rows ({len(bundle.u_index)}).")

    strategy_set = list(strategies)
    unknown_strategies = [strategy for strategy in strategy_set if strategy not in DEFAULT_STRATEGIES]
    if unknown_strategies:
        raise ValueError(f"Unsupported sampling strategies: {unknown_strategies}")

    selections: list[Selection] = []
    if "random" in strategy_set:
        selections.append(select_random(bundle, rn_count, random_seed))
    method_strategies = [strategy for strategy in strategy_set if strategy in PU_GUIDED_STRATEGIES]
    for method in bundle.methods:
        if "topk" in method_strategies:
            selections.append(select_topk(bundle, method, rn_count))
        if "score_proportional" in method_strategies:
            selections.append(select_score_proportional(bundle, method, rn_count, temperature, random_seed))
        if "peptide_balanced" in method_strategies:
            print(f"Selecting peptide-balanced RN rows for {method}...")
            selections.append(select_peptide_balanced(metadata_path, bundle, profile, method, rn_count, chunksize))
        if "hla_peptide_balanced" in method_strategies:
            print(f"Selecting HLA/peptide-balanced RN rows for {method}...")
            selections.append(select_hla_peptide_balanced(metadata_path, bundle, profile, method, rn_count, chunksize))

    strategy_outputs: dict[str, dict[str, Any]] = {}
    strategy_rows: list[dict[str, Any]] = []
    for selection in selections:
        dataset = selection_stem(selection)
        print(f"Writing {dataset} selection...")
        metadata = load_metadata_rows(metadata_path, selection.indices, chunksize)
        table = build_selection_table(bundle, metadata, selection)
        csv_path = output_dir / f"{dataset}_reliable_negatives.csv"
        table.to_csv(csv_path, index=False, encoding="utf-8-sig")
        summary = summarize_selection(table, profile)
        summary_path = output_dir / f"{dataset}_summary.json"
        summary_payload = {
            "dataset": dataset,
            "source_method": selection.method,
            "strategy": selection.name,
            "params": selection.params,
            "output": str(csv_path),
            "summary": summary,
        }
        summary_path.write_text(json.dumps(summary_payload, indent=2, default=str), encoding="utf-8")
        strategy_outputs[dataset] = {
            "csv": str(csv_path),
            "summary": str(summary_path),
            "source_method": selection.method,
            "strategy": selection.name,
            "params": selection.params,
            "metrics": summary,
        }
        strategy_rows.append(flatten_strategy_summary(dataset, selection, summary))

    strategy_summary = pd.DataFrame(strategy_rows)
    strategy_summary_path = output_dir / "strategy_summary.csv"
    strategy_summary.to_csv(strategy_summary_path, index=False, encoding="utf-8-sig")

    manifest = {
        "rn_output_dir": str(rn_output_dir),
        "metadata": str(metadata_path),
        "output_dir": str(output_dir),
        "rn_count": int(rn_count),
        "methods": bundle.methods,
        "strategies": strategy_set,
        "datasets": strategy_outputs,
        "strategy_summary": str(strategy_summary_path),
        "full_u_profile": {
            "rows": int(profile.rows),
            "unique_peptide": int(len(profile.peptide_counts)),
            "unique_HLA": int(len(profile.hla_counts)),
            "unique_HLA_peptide": int(len(profile.hla_peptide_counts)),
            "unique_CDR3b": int(len(profile.cdr3b_counts)),
        },
    }
    manifest_path = output_dir / "sampling_summary.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(json.dumps(manifest, indent=2, default=str))
    return manifest


def main() -> None:
    """Run the RN sampling experiment and print the final manifest."""
    args = parse_args()
    run_sampling_experiment(
        rn_output_dir=args.rn_output_dir,
        metadata_path=args.metadata,
        output_dir=args.output_dir,
        rn_count=args.rn_count,
        methods=args.methods,
        strategies=args.strategies,
        temperature=args.temperature,
        random_seed=args.random_seed,
        chunksize=args.chunksize,
    )


if __name__ == "__main__":
    main()
