"""Smoke test for the staged continuation workflow."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_module(path: Path, name: str):
    """Load a module from a file path for isolated smoke testing."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


staged_validation_module = load_module(
    Path(__file__).resolve().parents[1] / "rn_screener" / "staged_validation.py",
    "rn_screener_staged_validation_continue_smoke",
)
staged_continue_module = load_module(
    Path(__file__).resolve().parents[1] / "rn_screener" / "staged_continue.py",
    "rn_screener_staged_continue_smoke",
)


def write_sample_inputs(root: Path) -> tuple[Path, Path]:
    """Create small positive and negative CSV inputs for the smoke test."""
    positive_path = root / "positives.csv"
    negative_dir = root / "negatives"
    negative_dir.mkdir()

    positives = pd.DataFrame(
        {
            "CDR3b": [
                "CASSLGQETQYF",
                "CASSLGGETQYF",
                "CASSPGQETQYF",
                "CASSLGQDTQYF",
                "CASSLGAETQYF",
                "CASSLGQEAQYF",
                "CASSPGGETQYF",
                "CASSLGQETQFF",
                "CASSLGQETLYF",
                "CASSDGQETQYF",
                "CASSYGQETQYF",
                "CASSTGQETQYF",
            ],
            "Peptide": [
                "GILGFVFTL",
                "GILGFVFTL",
                "GILGFVFTL",
                "NLVPMVATV",
                "NLVPMVATV",
                "NLVPMVATV",
                "GLCTLVAML",
                "GLCTLVAML",
                "GLCTLVAML",
                "LLFGYPVYV",
                "LLFGYPVYV",
                "LLFGYPVYV",
            ],
            "HLA": ["HLA-A*02:01"] * 3 + ["HLA-A*11:01"] * 3 + ["HLA-B*07:02"] * 3 + ["HLA-A*24:02"] * 3,
        }
    )
    positives.to_csv(positive_path, index=False)

    negatives = pd.DataFrame(
        {
            "u_index": range(12),
            "CDR3b": [
                "CSARDSSYEQYF",
                "CSARDTSYEQYF",
                "CSVGTGGTNEQF",
                "CSVGTGATNEQF",
                "CQQYNSPLYTF",
                "CQQYNSPLDTF",
                "CATSRTGGELFF",
                "CATSRTGAELFF",
                "CASRDRGNEQFF",
                "CASRDRANEQFF",
                "CASSQETQYF",
                "CASSPRGGQFF",
            ],
            "HLA": ["A0201"] * 3 + ["A1101"] * 3 + ["B0702"] * 3 + ["A2402"] * 3,
            "peptide": [
                "GILGFVFTL",
                "GILGFVFTL",
                "GILGFVFTL",
                "NLVPMVATV",
                "NLVPMVATV",
                "NLVPMVATV",
                "GLCTLVAML",
                "GLCTLVAML",
                "GLCTLVAML",
                "LLFGYPVYV",
                "LLFGYPVYV",
                "LLFGYPVYV",
            ],
        }
    )
    negatives.to_csv(negative_dir / "random_reliable_negatives.csv", index=False)
    manifest = {
        "datasets": {
            "random": {
                "csv": str(negative_dir / "random_reliable_negatives.csv"),
                "source_method": None,
                "strategy": "random",
            }
        }
    }
    (negative_dir / "sampling_summary.json").write_text(json.dumps(manifest), encoding="utf-8")
    return positive_path, negative_dir


def main() -> None:
    """Run a minimal staged-continuation smoke test."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        positive_path, negative_dir = write_sample_inputs(tmp_path)
        output_dir = tmp_path / "staged_validation"

        initial_args = argparse.Namespace(
            positive_input=positive_path,
            negative_dir=negative_dir,
            output_dir=output_dir,
            datasets=["random"],
            classifiers=["random_forest"],
            feature_set="all",
            n_splits=2,
            inner_val_fraction=0.25,
            stage_count=2,
            random_seed=11,
            max_rows_per_class=None,
            positive_cdr3b_col=None,
            positive_peptide_col="Peptide",
            positive_hla_col=None,
            negative_cdr3b_col="CDR3b",
            negative_peptide_col=None,
            negative_hla_col=None,
            cdr3b_ngram_min=2,
            cdr3b_ngram_max=3,
            peptide_ngram_min=2,
            peptide_ngram_max=3,
            hla_ngram_min=2,
            hla_ngram_max=3,
            min_df=1,
            logistic_c=0.1,
            logistic_iter_per_stage=10,
            nb_alpha=1.0,
            rf_trees_per_stage=3,
            rf_max_depth=8,
            rf_min_samples_leaf=1,
            rf_max_samples=0.8,
            xgb_rounds_per_stage=5,
            xgb_max_depth=3,
            xgb_learning_rate=0.1,
            xgb_tree_method="hist",
            xgb_device="cpu",
            n_jobs=1,
            allow_windows_parallel=False,
            save_plots=False,
        )
        staged_validation_module.run_staged_validation_experiment(positive_path, negative_dir, output_dir, initial_args)

        continue_args = argparse.Namespace(
            run_dir=output_dir,
            classifiers=["random_forest"],
            datasets=["random"],
            max_total_stages=4,
            overfit_patience=10,
            train_mcc_min_delta=0.0,
            val_mcc_min_delta=0.0,
            plot_max_stage=None,
            refresh_plots_only=False,
            save_plots=False,
        )
        result = staged_continue_module.run_continuation(continue_args)
        model_manifest = result["updated_models"]["random_forest"]
        assert Path(model_manifest["stage_history"]).exists()
        assert Path(model_manifest["fold_summary"]).exists()
        assert Path(model_manifest["final_test_summary"]).exists()

        history = pd.read_csv(model_manifest["stage_history"])
        assert set(history["stage"]) == {0, 1, 2, 3, 4}
        assert len(history) == 10

        fold_one_history = pd.read_csv(output_dir / "random_forest" / "datasets" / "random" / "fold_1" / "logs" / "history.csv")
        assert fold_one_history["stage"].max() == 4
        assert (output_dir / "random_forest" / "datasets" / "random" / "fold_1" / "checkpoints" / "stage_04.joblib").exists()
        assert (output_dir / "random_forest" / "continuation_progress.json").exists()

        top_manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
        assert "continuation" in top_manifest
        print("staged_continue: ok")


if __name__ == "__main__":
    main()
