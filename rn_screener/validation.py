"""Shared loading, summarization, and plotting helpers for the validation pipeline."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

try:
    from xgboost import XGBClassifier
except ModuleNotFoundError:
    XGBClassifier = None


POSITIVE_INPUT = Path("data/positive_stats_output1/positive_cleaned_mouse_MHC_removed.csv")
NEGATIVE_DIR = Path("rn_sampling_strategies_50k_29")
SUPPORTED_DATASET_STRATEGIES = {"random", "topk", "score_proportional", "peptide_balanced", "hla_peptide_balanced"}


def resolve_runtime_n_jobs(requested_n_jobs: int, allow_windows_parallel: bool) -> int:
    """Apply the project's conservative Windows parallelism rule."""
    if os.name == "nt" and requested_n_jobs != 1 and not allow_windows_parallel:
        return 1
    return requested_n_jobs


def format_duration(seconds: float | None) -> str:
    """Format a duration in seconds as HH:MM:SS."""
    if seconds is None or seconds < 0:
        return "--:--:--"
    total_seconds = int(round(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def validate_optional_classifier_dependencies(classifiers: Iterable[str]) -> None:
    """Fail fast when optional classifier backends are unavailable."""
    requested = set(classifiers)
    if "xgboost" in requested and XGBClassifier is None:
        raise RuntimeError(
            "Classifier 'xgboost' was requested, but the xgboost package is not installed in the active Python environment."
        )


@dataclass(frozen=True)
class DatasetDefinition:
    """Describe one discovered reliable-negative dataset file."""
    name: str
    path: Path
    source_method: str
    strategy: str


@dataclass(frozen=True)
class InputColumns:
    """Record which source columns were used for normalized input loading."""
    cdr3b: str
    peptide: str
    hla: str | None


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


def require_columns(columns: Iterable[str], required: Iterable[str], path: Path) -> None:
    available = set(columns)
    missing = [column for column in required if column not in available]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")


def infer_cdr3b_column(columns: list[str], requested: str | None, path: Path) -> str:
    if requested is not None:
        require_columns(columns, [requested], path)
        return requested
    direct = ["CDR3b", "CDR3beta", f"CDR3{chr(0x03B2)}"]
    for candidate in direct:
        if candidate in columns:
            return candidate
    for column in columns:
        normalized = column.lower()
        if "cdr3" in normalized and ("b" in normalized or "beta" in normalized):
            return column
    if len(columns) >= 3:
        return columns[2]
    raise ValueError(f"Could not infer CDR3b column for {path}.")


def infer_peptide_column(columns: list[str], requested: str | None, path: Path) -> str:
    if requested is not None:
        require_columns(columns, [requested], path)
        return requested
    for candidate in ["Peptide", "peptide"]:
        if candidate in columns:
            return candidate
    raise ValueError(f"Could not infer peptide column for {path}.")


def infer_hla_column(columns: list[str], requested: str | None, path: Path) -> str | None:
    if requested is not None:
        require_columns(columns, [requested], path)
        return requested
    for candidate in ["HLA", "hla"]:
        if candidate in columns:
            return candidate
    return None


def normalize_sequence_series(values: pd.Series) -> pd.Series:
    return values.astype("string").fillna("").str.strip().str.upper()


def normalize_hla_series(values: pd.Series | None, rows: int) -> pd.Series:
    if values is None:
        return pd.Series(["MISSING"] * rows, dtype="string")
    normalized = values.astype("string").fillna("MISSING").str.strip().str.upper()
    normalized = normalized.str.replace("HLA-", "", regex=False)
    normalized = normalized.str.replace("*", "", regex=False)
    normalized = normalized.str.replace(":", "", regex=False)
    return normalized


def sample_rows(frame: pd.DataFrame, max_rows: int | None, random_seed: int) -> pd.DataFrame:
    if max_rows is None or len(frame) <= max_rows:
        return frame.reset_index(drop=True)
    return frame.sample(n=max_rows, random_state=random_seed).reset_index(drop=True)


def load_positive_frame(
    path: Path,
    cdr3b_column: str | None,
    peptide_column: str,
    hla_column: str | None,
    max_rows: int | None,
    random_seed: int,
) -> tuple[pd.DataFrame, InputColumns]:
    require_file(path)
    header = pd.read_csv(path, nrows=0, encoding="utf-8-sig")
    cdr3b = infer_cdr3b_column(header.columns.tolist(), cdr3b_column, path)
    peptide = infer_peptide_column(header.columns.tolist(), peptide_column, path)
    hla = infer_hla_column(header.columns.tolist(), hla_column, path)
    usecols = [cdr3b, peptide]
    if hla is not None:
        usecols.append(hla)
    data = pd.read_csv(path, usecols=usecols, encoding="utf-8-sig")
    data = sample_rows(data, max_rows, random_seed)
    hla_values = data[hla] if hla is not None else None
    frame = pd.DataFrame(
        {
            "CDR3b": normalize_sequence_series(data[cdr3b]),
            "Peptide": normalize_sequence_series(data[peptide]),
            "HLA": normalize_hla_series(hla_values, len(data)),
            "label": 1,
            "source": "positive",
            "source_id": np.arange(len(data), dtype=np.int64),
        }
    )
    return frame, InputColumns(cdr3b=cdr3b, peptide=peptide, hla=hla)


def load_negative_frame(
    definition: DatasetDefinition,
    cdr3b_column: str,
    peptide_column: str | None,
    hla_column: str | None,
    max_rows: int | None,
    random_seed: int,
) -> tuple[pd.DataFrame, InputColumns]:
    require_file(definition.path)
    header = pd.read_csv(definition.path, nrows=0, encoding="utf-8-sig")
    peptide = infer_peptide_column(header.columns.tolist(), peptide_column, definition.path)
    hla = infer_hla_column(header.columns.tolist(), hla_column, definition.path)
    require_columns(header.columns, [cdr3b_column, peptide], definition.path)
    usecols = [cdr3b_column, peptide]
    if hla is not None:
        usecols.append(hla)
    if "u_index" in header.columns:
        usecols.append("u_index")
    data = pd.read_csv(definition.path, usecols=usecols, encoding="utf-8-sig")
    data = sample_rows(data, max_rows, random_seed)
    hla_values = data[hla] if hla is not None else None
    source_id = data["u_index"].to_numpy(dtype=np.int64) if "u_index" in data.columns else np.arange(len(data), dtype=np.int64)
    frame = pd.DataFrame(
        {
            "CDR3b": normalize_sequence_series(data[cdr3b_column]),
            "Peptide": normalize_sequence_series(data[peptide]),
            "HLA": normalize_hla_series(hla_values, len(data)),
            "label": 0,
            "source": definition.name,
            "source_id": source_id,
        }
    )
    return frame, InputColumns(cdr3b=cdr3b_column, peptide=peptide, hla=hla)


def dataset_name_from_path(path: Path) -> str:
    suffix = "_reliable_negatives"
    stem = path.stem
    return stem[: -len(suffix)] if stem.endswith(suffix) else stem


def infer_strategy(name: str) -> str:
    for strategy in ["hla_peptide_balanced", "score_proportional", "peptide_balanced", "topk", "random"]:
        if name == strategy or name.endswith(f"_{strategy}"):
            return strategy
    return "unknown"


def infer_source_method(name: str, strategy: str) -> str:
    if strategy == "random":
        return "global_random"
    suffix = f"_{strategy}"
    return name[: -len(suffix)] if name.endswith(suffix) else "unknown"


def should_include_dataset(strategy: str, source_method: str) -> bool:
    if strategy not in SUPPORTED_DATASET_STRATEGIES:
        return False
    if strategy == "random":
        return True
    return source_method not in {"unknown", "global_random", ""}


def discover_negative_datasets(negative_dir: Path, requested: Iterable[str] | None = None) -> list[DatasetDefinition]:
    """Discover benchmark datasets under the RN sampling output directory."""
    require_file(negative_dir)
    requested_set = set(requested) if requested is not None else None
    discovered: dict[str, DatasetDefinition] = {}
    manifest_path = negative_dir / "sampling_summary.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for name, payload in manifest.get("datasets", {}).items():
            csv_path = Path(payload.get("csv", ""))
            if not csv_path.exists():
                csv_path = negative_dir / f"{name}_reliable_negatives.csv"
            if not csv_path.exists():
                continue
            strategy = str(payload.get("strategy") or infer_strategy(name))
            source_method = payload.get("source_method") or infer_source_method(name, strategy)
            if not should_include_dataset(strategy, str(source_method)):
                continue
            discovered[name] = DatasetDefinition(name=name, path=csv_path, source_method=str(source_method), strategy=strategy)

    for path in sorted(negative_dir.glob("*_reliable_negatives.csv")):
        name = dataset_name_from_path(path)
        if name in discovered:
            continue
        strategy = infer_strategy(name)
        source_method = infer_source_method(name, strategy)
        if not should_include_dataset(strategy, source_method):
            continue
        discovered[name] = DatasetDefinition(name=name, path=path, source_method=source_method, strategy=strategy)

    if requested_set is not None:
        missing = sorted(requested_set - set(discovered))
        if missing:
            raise ValueError(f"Requested datasets were not found under {negative_dir}: {missing}")
        ordered = [discovered[name] for name in requested if name in discovered]
    else:
        ordered = [discovered[name] for name in sorted(discovered)]

    if not ordered:
        raise ValueError(f"No negative dataset CSV files were found under {negative_dir}.")
    return ordered


def feature_columns_for_set(feature_set: str) -> list[str]:
    if feature_set == "all":
        return ["CDR3b", "Peptide", "HLA"]
    if feature_set in {"tcr_only", "no_shortcuts"}:
        return ["CDR3b"]
    raise ValueError(f"Unsupported feature_set: {feature_set}")


def flatten_text_column(values: Any) -> np.ndarray:
    return np.asarray(values).ravel()


def text_column_pipeline(ngram_range: tuple[int, int], min_df: int) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="")),
            ("flatten", FunctionTransformer(flatten_text_column, validate=False)),
            ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=ngram_range, lowercase=False, min_df=min_df)),
        ]
    )


def make_feature_transformer(
    feature_set: str,
    cdr3b_ngram: tuple[int, int],
    peptide_ngram: tuple[int, int],
    hla_ngram: tuple[int, int],
    min_df: int,
) -> ColumnTransformer:
    """Create the text feature transformer used by validation models."""
    transformer_by_column = {
        "CDR3b": ("cdr3b_tfidf", text_column_pipeline(cdr3b_ngram, min_df), ["CDR3b"]),
        "Peptide": ("peptide_tfidf", text_column_pipeline(peptide_ngram, min_df), ["Peptide"]),
        "HLA": ("hla_tfidf", text_column_pipeline(hla_ngram, min_df), ["HLA"]),
    }
    return ColumnTransformer([transformer_by_column[column] for column in feature_columns_for_set(feature_set)])


def hla_peptide_keys(frame: pd.DataFrame) -> pd.Series:
    return frame["HLA"].astype(str) + "|" + frame["Peptide"].astype(str)


def tuple_keys(frame: pd.DataFrame) -> pd.Series:
    return frame["CDR3b"].astype(str) + "|" + frame["Peptide"].astype(str) + "|" + frame["HLA"].astype(str)


def sample_keys(frame: pd.DataFrame) -> pd.Series:
    return frame["source"].astype(str) + "|" + frame["source_id"].astype(str)


def audit_overlap(frame: pd.DataFrame, train_index: np.ndarray, test_index: np.ndarray) -> dict[str, int]:
    """Measure potential train/test overlap across several biological keys."""
    train = frame.iloc[train_index]
    test = frame.iloc[test_index]
    train_peptides = set(train["Peptide"].astype(str))
    test_peptides = set(test["Peptide"].astype(str))
    train_hla_peptides = set(hla_peptide_keys(train))
    test_hla_peptides = set(hla_peptide_keys(test))
    train_samples = set(sample_keys(train))
    test_samples = set(sample_keys(test))
    train_tuples = set(tuple_keys(train))
    test_tuples = set(tuple_keys(test))
    train_cdr3b = set(train["CDR3b"].astype(str))
    test_cdr3b = set(test["CDR3b"].astype(str))
    overlap = len(train_cdr3b & test_cdr3b)
    return {
        "unique_train_peptides": len(train_peptides),
        "unique_test_peptides": len(test_peptides),
        "peptide_overlap": len(train_peptides & test_peptides),
        "unique_train_hla_peptides": len(train_hla_peptides),
        "unique_test_hla_peptides": len(test_hla_peptides),
        "hla_peptide_overlap": len(train_hla_peptides & test_hla_peptides),
        "unique_train_cdr3b": len(train_cdr3b),
        "unique_test_cdr3b": len(test_cdr3b),
        "cdr3b_overlap": overlap,
        "unique_train_tcr": len(train_cdr3b),
        "unique_test_tcr": len(test_cdr3b),
        "tcr_overlap": overlap,
        "sample_overlap": len(train_samples & test_samples),
        "tuple_overlap": len(train_tuples & test_tuples),
    }


def summarize_fold_metrics(fold_metrics: pd.DataFrame) -> pd.DataFrame:
    """Aggregate fold-level metrics into per-dataset summary rows."""
    group_columns = ["strategy_name", "pu_method", "sampling_strategy", "classifier", "split_mode", "feature_set"]
    metric_columns = [
        "roc_auc",
        "pr_auc",
        "accuracy",
        "bal_acc",
        "precision",
        "recall",
        "specificity",
        "f1",
        "mcc",
        "brier_score",
    ]
    overlap_columns = ["peptide_overlap", "hla_peptide_overlap", "cdr3b_overlap", "tcr_overlap", "sample_overlap", "tuple_overlap"]
    rows: list[dict[str, Any]] = []
    for key, group in fold_metrics.groupby(group_columns, dropna=False):
        row = dict(zip(group_columns, key))
        row["fold_count"] = int(len(group))
        row["seed_count"] = int(group["seed"].nunique())
        row["n_train_mean"] = float(group["n_train"].mean())
        row["n_test_mean"] = float(group["n_test"].mean())
        for metric in metric_columns:
            row[f"{metric}_mean"] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=0))
            row[f"{metric}_min"] = float(group[metric].min())
            row[f"{metric}_max"] = float(group[metric].max())
        for column in overlap_columns:
            row[f"{column}_max"] = int(group[column].max())
            row[f"{column}_mean"] = float(group[column].mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["split_mode", "feature_set", "classifier", "sampling_strategy", "strategy_name"]).reset_index(drop=True)


def build_ranking_summary(summary_metrics: pd.DataFrame) -> pd.DataFrame:
    """Build ranking tables from mean MCC and PR-AUC values."""
    group_columns = ["classifier", "split_mode", "feature_set"]
    ranked_frames: list[pd.DataFrame] = []
    for _, group in summary_metrics.groupby(group_columns, dropna=False):
        ranked = group.copy()
        ranked["mcc_rank"] = ranked["mcc_mean"].rank(method="min", ascending=False)
        ranked["pr_auc_rank"] = ranked["pr_auc_mean"].rank(method="min", ascending=False)
        ranked["mean_rank"] = ranked[["mcc_rank", "pr_auc_rank"]].mean(axis=1)
        ranked["rank_std"] = ranked[["mcc_rank", "pr_auc_rank"]].std(axis=1, ddof=0)
        ranked_frames.append(ranked)
    columns = [
        "strategy_name",
        "pu_method",
        "sampling_strategy",
        "classifier",
        "split_mode",
        "feature_set",
        "mcc_mean",
        "pr_auc_mean",
        "mcc_rank",
        "pr_auc_rank",
        "mean_rank",
        "rank_std",
    ]
    return pd.concat(ranked_frames, ignore_index=True)[columns].sort_values(
        ["split_mode", "feature_set", "classifier", "mean_rank", "strategy_name"]
    )


def load_matplotlib_pyplot() -> Any:
    """Import matplotlib with the non-interactive Agg backend."""
    try:
        import matplotlib
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Plot output requires matplotlib in the active Python environment. "
            "Use .venv\\Scripts\\python.exe or install matplotlib for the interpreter "
            "that runs the validation command."
        ) from exc
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_figure(plt: Any, fig: Any, path: Path) -> Path:
    """Save one figure to disk and close it immediately."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def configure_plot_fonts(plt: Any) -> None:
    """Configure a font fallback list that supports English and Chinese labels."""
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
