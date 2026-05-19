"""Smoke test for the fixed-stage dataset validation workflow."""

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
    "rn_screener_staged_validation_fixed_stage_smoke",
)
fixed_stage_module = load_module(
    Path(__file__).resolve().parents[1] / "rn_screener" / "fixed_stage_dataset_validation.py",
    "rn_screener_fixed_stage_dataset_validation_smoke",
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
    negatives.sample(frac=1.0, random_state=4).to_csv(
        negative_dir / "method_a_topk_reliable_negatives.csv",
        index=False,
    )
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
    """Run a minimal end-to-end fixed-stage validation smoke test."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        original_argv = sys.argv[:]
        try:
            sys.argv = ["fixed_stage_dataset_validation.py", "--staged-run-dir", str(tmp_path / "staged")]
            parsed_defaults = fixed_stage_module.parse_args()
            assert parsed_defaults.classifiers == ["logistic", "complement_nb", "random_forest"]

            sys.argv = [
                "fixed_stage_dataset_validation.py",
                "--staged-run-dir",
                str(tmp_path / "staged"),
                "--classifiers",
                "xgboost",
            ]
            parsed_xgboost = fixed_stage_module.parse_args()
            assert parsed_xgboost.classifiers == ["xgboost"]
        finally:
            sys.argv = original_argv

        positive_path, negative_dir = write_sample_inputs(tmp_path)
        staged_output = tmp_path / "staged_validation"
        classifiers = ["logistic", "complement_nb", "random_forest"]
        if importlib.util.find_spec("xgboost") is not None:
            classifiers.append("xgboost")

        staged_args = argparse.Namespace(
            positive_input=positive_path,
            negative_dir=negative_dir,
            output_dir=staged_output,
            datasets=["random"],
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
        staged_validation_module.run_staged_validation_experiment(
            positive_path,
            negative_dir,
            staged_output,
            staged_args,
        )

        fixed_output = tmp_path / "fixed_stage_validation"
        fixed_args = argparse.Namespace(
            staged_run_dir=staged_output,
            positive_input=positive_path,
            negative_dir=negative_dir,
            output_dir=fixed_output,
            datasets=None,
            classifiers=classifiers,
            feature_set="all",
            n_splits=2,
            inner_val_fraction=0.25,
            random_seed=13,
            max_rows_per_class=None,
            positive_cdr3b_col=None,
            positive_peptide_col="Peptide",
            positive_hla_col=None,
            negative_cdr3b_col="CDR3b",
            negative_peptide_col=None,
            negative_hla_col=None,
            cdr3b_ngram_min=3,
            cdr3b_ngram_max=5,
            peptide_ngram_min=2,
            peptide_ngram_max=4,
            hla_ngram_min=2,
            hla_ngram_max=4,
            min_df=1,
            logistic_c=0.1,
            logistic_iter_per_stage=50,
            nb_alpha=1.0,
            rf_trees_per_stage=5,
            rf_max_depth=20,
            rf_min_samples_leaf=2,
            rf_max_samples=0.1,
            xgb_rounds_per_stage=30,
            xgb_max_depth=6,
            xgb_learning_rate=0.1,
            xgb_tree_method="hist",
            xgb_device="cpu",
            n_jobs=1,
            allow_windows_parallel=False,
            save_plots=True,
            save_stage_artifacts=True,
            stage_artifact_mode="full",
            no_progress=True,
        )
        manifest = fixed_stage_module.run_fixed_stage_dataset_validation(
            staged_run_dir=staged_output,
            positive_input=positive_path,
            negative_dir=negative_dir,
            output_dir=fixed_output,
            args=fixed_args,
        )

        assert Path(manifest["output_dir"]).exists()
        assert set(manifest["classifier_outputs"]) == set(classifiers)
        assert Path(manifest["progress_file"]).exists()
        assert Path(manifest["validation_log"]).exists()
        assert len(manifest["datasets"]) == 2

        for classifier_name in classifiers:
            classifier_manifest = manifest["classifier_outputs"][classifier_name]
            classifier_dir = fixed_output / classifier_name
            assert classifier_dir.exists()
            assert Path(classifier_manifest["fold_metrics"]).exists()
            assert Path(classifier_manifest["summary_metrics"]).exists()
            assert Path(classifier_manifest["ranking_summary"]).exists()
            assert Path(classifier_manifest["validation_log"]).exists()
            assert Path(classifier_manifest["plots"]["mcc"]).exists()
            assert Path(classifier_manifest["plots"]["pr_auc"]).exists()
            assert Path(classifier_manifest["stage_outputs"]["stage_history"]).exists()
            assert Path(classifier_manifest["stage_outputs"]["stage_summary_by_dataset"]).exists()
            assert Path(classifier_manifest["stage_outputs"]["stage_summary_overall"]).exists()
            assert len(classifier_manifest["stage_outputs"]["training_curves"]) == 2

            fold_metrics = pd.read_csv(classifier_manifest["fold_metrics"])
            summary_metrics = pd.read_csv(classifier_manifest["summary_metrics"])
            ranking_summary = pd.read_csv(classifier_manifest["ranking_summary"])
            stage_history = pd.read_csv(classifier_manifest["stage_outputs"]["stage_history"])

            assert len(fold_metrics) == 4
            assert len(summary_metrics) == 2
            assert len(ranking_summary) == 2
            expected_max_stage = int(classifier_manifest["fixed_stage"])
            assert set(stage_history["stage"]) == set(range(expected_max_stage + 1))
            assert set(summary_metrics["strategy_name"]) == {"random", "method_a_topk"}
            assert {"mcc_mean", "mcc_std", "pr_auc_mean", "pr_auc_std", "roc_auc_mean", "f1_mean", "precision_mean", "recall_mean"} <= set(summary_metrics.columns)
            assert summary_metrics["fixed_stage"].nunique() == 1
            assert classifier_manifest["fixed_stage_training_mode"] == "incremental_stage_trace"

            fold_dir = classifier_dir / "datasets" / "random" / "fold_1"
            assert (fold_dir / "split" / "split_ids.csv").exists()
            assert (fold_dir / "checkpoints" / "stage_01.joblib").exists()
            assert (fold_dir / "checkpoints" / "reference_inner_stage.joblib").exists()
            assert (fold_dir / "checkpoints" / "final_outer_train_fixed_stage.joblib").exists()
            assert (fold_dir / "logs" / "history.csv").exists()
            assert (fold_dir / "eval" / "reference_stage_val_metrics.json").exists()
            assert (fold_dir / "eval" / "test_metrics.json").exists()
            assert (fold_dir / "metadata" / "reference_stage.json").exists()

        summary_output = tmp_path / "fixed_stage_validation_summary_mode"
        summary_args = argparse.Namespace(
            staged_run_dir=staged_output,
            positive_input=positive_path,
            negative_dir=negative_dir,
            output_dir=summary_output,
            datasets=None,
            classifiers=["logistic"],
            feature_set="all",
            n_splits=2,
            inner_val_fraction=0.25,
            random_seed=17,
            max_rows_per_class=None,
            positive_cdr3b_col=None,
            positive_peptide_col="Peptide",
            positive_hla_col=None,
            negative_cdr3b_col="CDR3b",
            negative_peptide_col=None,
            negative_hla_col=None,
            cdr3b_ngram_min=3,
            cdr3b_ngram_max=5,
            peptide_ngram_min=2,
            peptide_ngram_max=4,
            hla_ngram_min=2,
            hla_ngram_max=4,
            min_df=1,
            logistic_c=0.1,
            logistic_iter_per_stage=50,
            rf_trees_per_stage=5,
            rf_max_depth=20,
            rf_min_samples_leaf=2,
            rf_max_samples=0.1,
            xgb_rounds_per_stage=30,
            xgb_max_depth=6,
            xgb_learning_rate=0.1,
            xgb_tree_method="hist",
            xgb_device="cpu",
            n_jobs=1,
            allow_windows_parallel=False,
            save_plots=True,
            save_stage_artifacts=True,
            stage_artifact_mode="summary",
            no_progress=True,
        )
        summary_manifest = fixed_stage_module.run_fixed_stage_dataset_validation(
            staged_run_dir=staged_output,
            positive_input=positive_path,
            negative_dir=negative_dir,
            output_dir=summary_output,
            args=summary_args,
        )

        logistic_summary = summary_manifest["classifier_outputs"]["logistic"]
        assert logistic_summary["stage_artifact_mode"] == "summary"
        assert Path(logistic_summary["stage_outputs"]["stage_history"]).exists()
        assert Path(logistic_summary["stage_outputs"]["stage_summary_by_dataset"]).exists()
        assert Path(logistic_summary["stage_outputs"]["stage_summary_overall"]).exists()
        assert len(logistic_summary["stage_outputs"]["training_curves"]) == 2
        assert not (summary_output / "logistic" / "datasets" / "random" / "fold_1").exists()

        single_dataset_output = tmp_path / "fixed_stage_single_dataset_summary"
        single_dataset_args = argparse.Namespace(
            datasets=["method_a_topk"],
            exclude_random_baseline=False,
            classifiers=["logistic"],
            feature_set="all",
            n_splits=2,
            inner_val_fraction=0.25,
            random_seed=19,
            max_rows_per_class=None,
            positive_cdr3b_col=None,
            positive_peptide_col="Peptide",
            positive_hla_col=None,
            negative_cdr3b_col="CDR3b",
            negative_peptide_col=None,
            negative_hla_col=None,
            cdr3b_ngram_min=3,
            cdr3b_ngram_max=5,
            peptide_ngram_min=2,
            peptide_ngram_max=4,
            hla_ngram_min=2,
            hla_ngram_max=4,
            min_df=1,
            logistic_c=0.1,
            logistic_iter_per_stage=50,
            rf_trees_per_stage=5,
            rf_max_depth=20,
            rf_min_samples_leaf=2,
            rf_max_samples=0.1,
            xgb_rounds_per_stage=30,
            xgb_max_depth=6,
            xgb_learning_rate=0.1,
            xgb_tree_method="hist",
            xgb_device="cpu",
            n_jobs=1,
            allow_windows_parallel=False,
            save_plots=True,
            save_stage_artifacts=True,
            stage_artifact_mode="summary",
            no_progress=True,
        )
        single_dataset_manifest = fixed_stage_module.run_fixed_stage_dataset_validation(
            staged_run_dir=staged_output,
            positive_input=positive_path,
            negative_dir=negative_dir,
            output_dir=single_dataset_output,
            args=single_dataset_args,
        )

        single_logistic_summary = single_dataset_manifest["classifier_outputs"]["logistic"]
        assert len(single_logistic_summary["stage_outputs"]["training_curves"]) == 1
        assert Path(single_logistic_summary["stage_outputs"]["stage_summary_by_dataset"]).exists()
        assert Path(single_logistic_summary["stage_outputs"]["stage_summary_overall"]).exists()

        override_missing_output = tmp_path / "fixed_stage_override_missing_classifier"
        override_missing_args = argparse.Namespace(
            staged_run_dir=staged_output,
            positive_input=positive_path,
            negative_dir=negative_dir,
            output_dir=override_missing_output,
            datasets=["method_a_topk"],
            exclude_random_baseline=False,
            classifiers=["complement_nb"],
            feature_set="all",
            n_splits=2,
            inner_val_fraction=0.25,
            random_seed=23,
            max_rows_per_class=None,
            positive_cdr3b_col=None,
            positive_peptide_col="Peptide",
            positive_hla_col=None,
            negative_cdr3b_col="CDR3b",
            negative_peptide_col=None,
            negative_hla_col=None,
            cdr3b_ngram_min=3,
            cdr3b_ngram_max=5,
            peptide_ngram_min=2,
            peptide_ngram_max=4,
            hla_ngram_min=2,
            hla_ngram_max=4,
            min_df=1,
            logistic_c=0.1,
            logistic_iter_per_stage=50,
            nb_alpha=1.0,
            rf_trees_per_stage=5,
            rf_max_depth=20,
            rf_min_samples_leaf=2,
            rf_max_samples=0.1,
            xgb_rounds_per_stage=30,
            xgb_max_depth=6,
            xgb_learning_rate=0.1,
            xgb_tree_method="hist",
            xgb_device="cpu",
            n_jobs=1,
            allow_windows_parallel=False,
            save_plots=False,
            save_stage_artifacts=True,
            stage_artifact_mode="summary",
            override_fixed_stage=2,
            no_progress=True,
        )

        staged_manifest_path = staged_output / "manifest.json"
        staged_manifest = json.loads(staged_manifest_path.read_text(encoding="utf-8"))
        staged_manifest["model_outputs"].pop("complement_nb", None)
        staged_manifest_path.write_text(json.dumps(staged_manifest, indent=2), encoding="utf-8")

        override_manifest = fixed_stage_module.run_fixed_stage_dataset_validation(
            staged_run_dir=staged_output,
            positive_input=positive_path,
            negative_dir=negative_dir,
            output_dir=override_missing_output,
            args=override_missing_args,
        )

        override_nb_manifest = override_manifest["classifier_outputs"]["complement_nb"]
        assert override_manifest["fixed_stages"]["complement_nb"]["best_stage"] == 2
        assert override_manifest["fixed_stages"]["complement_nb"]["selection_source"] == "override_fixed_stage"
        assert override_manifest["fixed_stages"]["complement_nb"]["stage_summary_overall"] is None
        assert Path(override_nb_manifest["fold_metrics"]).exists()
        assert Path(override_nb_manifest["stage_outputs"]["stage_history"]).exists()

        print("fixed_stage_dataset_validation: ok")


if __name__ == "__main__":
    main()
