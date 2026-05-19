"""Preview and validate example TCR-pMHC input tables.

This lightweight script is intended for the GitHub example data only. It checks
that the positive and unlabeled candidate tables expose the columns expected by
the feature-extraction and reliable-negative construction workflow.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_POSITIVE = Path("data/example_data/example_positive_samples.csv")
DEFAULT_UNLABELED = Path("data/example_data/example_unlabeled_candidates.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the example input tables.")
    parser.add_argument("--positive-input", type=Path, default=DEFAULT_POSITIVE)
    parser.add_argument("--unlabeled-input", type=Path, default=DEFAULT_UNLABELED)
    parser.add_argument("--preview-rows", type=int, default=5)
    return parser.parse_args()


def require_columns(frame: pd.DataFrame, required: list[str], path: Path) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")


def main() -> None:
    args = parse_args()
    positive = pd.read_csv(args.positive_input)
    unlabeled = pd.read_csv(args.unlabeled_input)

    require_columns(positive, ["CDR3β", "Peptide", "HLA"], args.positive_input)
    require_columns(unlabeled, ["CDR3b", "peptide", "HLA"], args.unlabeled_input)

    print("Positive table")
    print(f"  path: {args.positive_input}")
    print(f"  rows: {len(positive)}")
    print(f"  columns: {', '.join(positive.columns)}")
    print(positive.head(args.preview_rows).to_string(index=False))

    print("\nUnlabeled candidate table")
    print(f"  path: {args.unlabeled_input}")
    print(f"  rows: {len(unlabeled)}")
    print(f"  columns: {', '.join(unlabeled.columns)}")
    print(unlabeled.head(args.preview_rows).to_string(index=False))


if __name__ == "__main__":
    main()
