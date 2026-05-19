"""Smoke test for reliable-negative sampling strategy generation."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rn_screener.sampling import run_sampling_experiment


def write_method(root: Path, method: str, ranks: list[int], selected: list[int]) -> None:
    """Create one minimal per-method RN output directory."""
    method_dir = root / method
    method_dir.mkdir(parents=True)
    total = len(ranks)
    confidence = 1.0 - (np.asarray(ranks, dtype=np.float32) - 1.0) / float(total - 1)
    pd.DataFrame(
        {
            "u_index": np.arange(total, dtype=np.int64),
            "rn_score": np.asarray(ranks, dtype=np.float32),
            "rn_confidence": confidence,
            "rn_rank": ranks,
        }
    ).to_csv(method_dir / "u_scores.csv", index=False)
    pd.DataFrame({"u_index": selected}).to_csv(method_dir / "reliable_negatives.csv", index=False)
    (method_dir / "summary.json").write_text(json.dumps({"method": method}), encoding="utf-8")


def main() -> None:
    """Run a compact RN sampling smoke test."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        output_root = tmp_path / "rn_outputs"
        metadata_path = tmp_path / "metadata.csv"
        result_dir = tmp_path / "sampling"

        metadata = pd.DataFrame(
            {
                "peptide": ["pep_a"] * 4 + ["pep_b"] * 4 + ["pep_c"] * 4,
                "HLA": ["A"] * 6 + ["B"] * 6,
                "CDR3b": [f"CASS{i % 5}" for i in range(12)],
            }
        )
        metadata.to_csv(metadata_path, index=False)

        write_method(output_root, "method_a", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], [0, 1, 2, 3])
        write_method(output_root, "method_b", [5, 4, 3, 2, 1, 6, 7, 8, 12, 11, 10, 9], [1, 2, 3, 4])
        write_method(output_root, "method_c", [9, 8, 7, 6, 5, 4, 3, 2, 1, 10, 11, 12], [5, 6, 7, 8])

        manifest = run_sampling_experiment(
            rn_output_dir=output_root,
            metadata_path=metadata_path,
            output_dir=result_dir,
            rn_count=6,
            methods=["method_a", "method_b", "method_c"],
            temperature=0.2,
            random_seed=3,
            chunksize=5,
        )

        assert Path(manifest["strategy_summary"]).exists()
        summary = pd.read_csv(manifest["strategy_summary"])
        expected_datasets = {"random"}
        for method in ["method_a", "method_b", "method_c"]:
            for strategy in ["topk", "score_proportional", "peptide_balanced", "hla_peptide_balanced"]:
                expected_datasets.add(f"{method}_{strategy}")
        assert set(summary["dataset"]) == expected_datasets
        assert set(summary["strategy"]) == {
            "random",
            "topk",
            "score_proportional",
            "peptide_balanced",
            "hla_peptide_balanced",
        }
        assert len(summary) == 13

        for dataset in summary["dataset"]:
            rows = pd.read_csv(result_dir / f"{dataset}_reliable_negatives.csv")
            assert len(rows) == 6
            assert "source_method" in rows.columns
            assert "source_rn_confidence" in rows.columns

        random_rows = pd.read_csv(result_dir / "random_reliable_negatives.csv")
        assert set(random_rows["source_method"]) == {"global_random"}

        peptide_balanced = pd.read_csv(result_dir / "method_a_peptide_balanced_reliable_negatives.csv")
        assert peptide_balanced["peptide"].value_counts().to_dict() == {"pep_a": 2, "pep_b": 2, "pep_c": 2}

        hla_peptide_balanced = pd.read_csv(result_dir / "method_a_hla_peptide_balanced_reliable_negatives.csv")
        joint_counts = hla_peptide_balanced.groupby(["HLA", "peptide"]).size().to_dict()
        assert joint_counts == {
            ("A", "pep_a"): 2,
            ("A", "pep_b"): 2,
            ("B", "pep_b"): 1,
            ("B", "pep_c"): 1,
        }
        print("rn_sampling: ok")


if __name__ == "__main__":
    main()
