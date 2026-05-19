"""Build numeric sequence-derived features for RN screening experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


POSITIVE_INPUT = Path("data/positive_stats_output1/positive_cleaned_mouse_MHC_removed.csv")
UNLABELED_INPUT = Path("data/omics_neg_with_HLA_peptide.csv")
OUTPUT_DIR = Path("rn_features")
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the feature-building step."""
    parser = argparse.ArgumentParser(
        description="Build numeric RN-screening features from CDR3b and Peptide sequences."
    )
    parser.add_argument("--positive-input", type=Path, default=POSITIVE_INPUT)
    parser.add_argument("--unlabeled-input", type=Path, default=UNLABELED_INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--positive-cdr3b-col", default=None)
    parser.add_argument("--positive-peptide-col", default="Peptide")
    parser.add_argument("--unlabeled-cdr3b-col", default="CDR3b")
    parser.add_argument("--unlabeled-peptide-col", default="peptide")
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument("--max-unlabeled-rows", type=int, default=None)
    return parser.parse_args()


def require_columns(df: pd.DataFrame, columns: Iterable[str], path: Path) -> None:
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")


def infer_positive_cdr3b_column(columns: list[str], requested: str | None) -> str:
    if requested is not None:
        if requested not in columns:
            raise ValueError(f"Requested positive CDR3b column '{requested}' was not found.")
        return requested
    for candidate in ["CDR3b", "CDR3beta", "CDR3β", "CDR3尾"]:
        if candidate in columns:
            return candidate
    if len(columns) >= 3:
        # The current positive file stores CDR3 beta as the third column.
        return columns[2]
    raise ValueError("Could not infer positive CDR3b column.")


def normalize_sequence(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().upper()


def sequence_feature_names(prefix: str) -> list[str]:
    return [
        f"{prefix}_length",
        f"{prefix}_unknown_fraction",
        *[f"{prefix}_aa_fraction_{aa}" for aa in AMINO_ACIDS],
    ]


def feature_names() -> list[str]:
    return [*sequence_feature_names("CDR3b"), *sequence_feature_names("Peptide")]


def sequence_features(values: Iterable[object]) -> np.ndarray:
    rows: list[list[float]] = []
    aa_index = {aa: idx for idx, aa in enumerate(AMINO_ACIDS)}
    for value in values:
        seq = normalize_sequence(value)
        length = len(seq)
        counts = np.zeros(len(AMINO_ACIDS), dtype=np.float32)
        unknown = 0
        for char in seq:
            idx = aa_index.get(char)
            if idx is None:
                unknown += 1
            else:
                counts[idx] += 1.0
        denominator = float(length) if length else 1.0
        fractions = counts / denominator
        rows.append([float(length), float(unknown) / denominator, *fractions.tolist()])
    return np.asarray(rows, dtype=np.float32)


def pair_features(cdr3b: pd.Series, peptide: pd.Series) -> np.ndarray:
    return np.hstack([sequence_features(cdr3b), sequence_features(peptide)]).astype(np.float32)


def count_csv_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        return max(0, sum(1 for _ in handle) - 1)


def write_metadata_chunk(chunk: pd.DataFrame, path: Path, write_header: bool, row_offset: int) -> None:
    preferred = ["Donor", "pMHC", "HLA", "peptide", "CDR3b", "Binding", "Count", "Source"]
    cols = [column for column in preferred if column in chunk.columns]
    metadata = chunk[cols].copy()
    metadata.insert(0, "original_row_number", np.arange(row_offset + 1, row_offset + len(chunk) + 1))
    metadata.to_csv(path, mode="a", header=write_header, index=False, encoding="utf-8-sig")


def main() -> None:
    """Build feature matrices and metadata files for positive and unlabeled inputs."""
    args = parse_args()
    for path in [args.positive_input, args.unlabeled_input]:
        if not path.exists():
            raise FileNotFoundError(path)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    positive_header = pd.read_csv(args.positive_input, nrows=0)
    positive_cdr3b_col = infer_positive_cdr3b_column(positive_header.columns.tolist(), args.positive_cdr3b_col)
    require_columns(positive_header, [positive_cdr3b_col, args.positive_peptide_col], args.positive_input)

    unlabeled_header = pd.read_csv(args.unlabeled_input, nrows=0)
    require_columns(unlabeled_header, [args.unlabeled_cdr3b_col, args.unlabeled_peptide_col], args.unlabeled_input)

    positive = pd.read_csv(args.positive_input)
    x_pos = pair_features(positive[positive_cdr3b_col], positive[args.positive_peptide_col])
    x_pos_path = args.output_dir / "X_pos.npy"
    np.save(x_pos_path, x_pos)

    p_metadata_path = args.output_dir / "P_metadata.csv"
    p_metadata = positive[[positive_cdr3b_col, args.positive_peptide_col]].copy()
    p_metadata.columns = ["CDR3b", "Peptide"]
    p_metadata.insert(0, "positive_index", np.arange(len(p_metadata)))
    p_metadata.to_csv(p_metadata_path, index=False, encoding="utf-8-sig")

    total_unlabeled = count_csv_rows(args.unlabeled_input)
    if args.max_unlabeled_rows is not None:
        total_unlabeled = min(total_unlabeled, args.max_unlabeled_rows)
    x_unlabeled_path = args.output_dir / "X_unlabeled.npy"
    x_unlabeled = np.lib.format.open_memmap(
        x_unlabeled_path,
        mode="w+",
        dtype=np.float32,
        shape=(total_unlabeled, x_pos.shape[1]),
    )

    u_metadata_path = args.output_dir / "U_metadata.csv"
    if u_metadata_path.exists():
        u_metadata_path.unlink()

    written = 0
    write_header = True
    reader = pd.read_csv(args.unlabeled_input, chunksize=args.chunksize)
    for chunk_index, chunk in enumerate(reader, start=1):
        if args.max_unlabeled_rows is not None:
            remaining = args.max_unlabeled_rows - written
            if remaining <= 0:
                break
            chunk = chunk.head(remaining)

        require_columns(chunk, [args.unlabeled_cdr3b_col, args.unlabeled_peptide_col], args.unlabeled_input)
        features = pair_features(chunk[args.unlabeled_cdr3b_col], chunk[args.unlabeled_peptide_col])
        next_written = written + len(features)
        x_unlabeled[written:next_written, :] = features
        write_metadata_chunk(chunk, u_metadata_path, write_header, written)
        write_header = False
        written = next_written
        print(f"processed chunk {chunk_index}: unlabeled_rows={written}")

        if written >= total_unlabeled:
            break

    x_unlabeled.flush()
    names_path = args.output_dir / "feature_names.json"
    names_path.write_text(json.dumps(feature_names(), indent=2), encoding="utf-8")
    summary = {
        "positive_input": str(args.positive_input),
        "unlabeled_input": str(args.unlabeled_input),
        "output_dir": str(args.output_dir),
        "positive_cdr3b_column": positive_cdr3b_col,
        "positive_peptide_column": args.positive_peptide_col,
        "unlabeled_cdr3b_column": args.unlabeled_cdr3b_col,
        "unlabeled_peptide_column": args.unlabeled_peptide_col,
        "feature_method": "CDR3b and Peptide amino-acid composition plus length and unknown fraction",
        "feature_count": len(feature_names()),
        "positive_rows": int(len(x_pos)),
        "unlabeled_rows": int(written),
        "outputs": {
            "X_pos": str(x_pos_path),
            "X_unlabeled": str(x_unlabeled_path),
            "P_metadata": str(p_metadata_path),
            "U_metadata": str(u_metadata_path),
            "feature_names": str(names_path),
            "summary": str(args.output_dir / "feature_build_summary.json"),
        },
    }
    (args.output_dir / "feature_build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
