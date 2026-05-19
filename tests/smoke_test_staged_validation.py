"""Smoke test for staged validation and best-stage selection."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_staged_module():
    """Load the staged validation module from the source tree."""
    module_path = Path(__file__).resolve().parents[1] / "rn_screener" / "staged_validation.py"
    spec = importlib.util.spec_from_file_location("rn_screener_staged_validation_smoke", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


staged_validation_module = load_staged_module()
run_staged_validation_experiment = staged_validation_module.run_staged_validation_experiment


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
    negatives.sample(frac=1.0, random_state=4).to_csv(negative_dir / "method_a_topk_reliable_negatives.csv", index=False)
    manifest = {
        "datasets": {
            "random": {
                "csv": str(negative_dir / "random_reliable_negatives.csv"),
                "source_method": None,
                "strategy": "random",
            },
            "method_a_topk": {
                "csv": str(negative_dir / "method_a_topk_reliable_negatives.csv"),
                "source_method": "method_a",
                "strategy": "topk",
            },
        }
    }
    (negative_dir / "sampling_summary.json").write_text(json.dumps(manifest), encoding="utf-8")
    return positive_path, negative_dir


def main() -> None:
    """Run a compact staged-validation smoke test."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        original_argv = sys.argv[:]
        try:
            sys.argv = ["staged_validation.py"]
            parsed_defaults = staged_validation_module.parse_args()
            assert parsed_defaults.classifiers == ["logistic", "complement_nb", "random_forest"]

            sys.argv = ["staged_validation.py", "--classifiers", "xgboost"]
            parsed_xgboost = staged_validation_module.parse_args()
            assert parsed_xgboost.classifiers == ["xgboost"]
        finally:
            sys.argv = original_argv

        positive_path, negative_dir = write_sample_inputs(tmp_path)
        output_dir = tmp_path / "staged_validation"
        classifiers = ["logistic", "complement_nb", "random_forest"]
        if importlib.util.find_spec("xgboost") is not None:
            classifiers.append("xgboost")
        args = argparse.Namespace(
            positive_input=positive_path,
            negative_dir=negative_dir,
            output_dir=output_dir,
            datasets=None,
            classifiers=classifiers,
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
        manifest = run_staged_validation_experiment(positive_path, negative_dir, output_dir, args)
        assert Path(manifest["output_dir"]).exists()
        assert set(manifest["model_outputs"]) == set(classifiers)

        for classifier_name in classifiers:
            model_manifest = manifest["model_outputs"][classifier_name]
            model_dir = Path(model_manifest["model_dir"])
            assert model_dir.exists()
            assert Path(model_manifest["training_log"]).exists()
            assert Path(model_manifest["progress_file"]).exists()
            assert Path(model_manifest["stage_history"]).exists()
            assert Path(model_manifest["fold_summary"]).exists()
            assert Path(model_manifest["final_test_summary"]).exists()

            history = pd.read_csv(model_manifest["stage_history"])
            fold_summary = pd.read_csv(model_manifest["fold_summary"])
            assert len(history) == 12
            assert len(fold_summary) == 4
            assert set(history["stage"]) == {0, 1, 2}
            assert set(fold_summary["best_stage"]).issubset({1, 2})

            fold_dir = model_dir / "datasets" / "random" / "fold_1"
            assert (fold_dir / "split" / "split_ids.csv").exists()
            assert (fold_dir / "checkpoints" / "stage_01.joblib").exists()
            assert (fold_dir / "checkpoints" / "best_inner_stage.joblib").exists()
            assert (fold_dir / "checkpoints" / "final_outer_train_best_stage.joblib").exists()
            assert (fold_dir / "logs" / "history.csv").exists()
            assert (fold_dir / "eval" / "best_stage_val_metrics.json").exists()
            assert (fold_dir / "eval" / "test_metrics.json").exists()
            assert (fold_dir / "metadata" / "best_stage.json").exists()
            assert history.loc[history["stage"] == 0, "stage_size"].eq(0).all()

        print("staged_validation: ok")


if __name__ == "__main__":
    main()
