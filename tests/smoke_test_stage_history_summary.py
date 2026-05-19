"""Smoke test for stage-history aggregation and overfitting summaries."""

from __future__ import annotations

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


summary_module = load_module(
    Path(__file__).resolve().parents[1] / "rn_screener" / "stage_history_summary.py",
    "rn_screener_stage_history_summary_smoke",
)


def sample_history_rows(classifier_name: str, dataset_name: str, fold_id: int) -> list[dict[str, object]]:
    """Build a compact stage-history sample for one classifier/dataset/fold."""
    base_shift = {
        "logistic": 0.00,
        "complement_nb": 0.02,
        "random_forest": 0.03,
        "xgboost": 0.05,
    }[classifier_name]
    dataset_shift = 0.01 if dataset_name == "method_a_topk" else 0.0
    fold_shift = 0.005 if fold_id == 2 else 0.0
    rows: list[dict[str, object]] = []
    for stage in [0, 1, 2]:
        train_loss = 0.70 - 0.10 * stage - base_shift - dataset_shift - fold_shift
        val_loss = train_loss + 0.02 + 0.01 * stage
        train_mcc = min(0.95, 0.30 * stage + base_shift + dataset_shift + fold_shift)
        val_mcc = max(0.0, train_mcc - (0.03 + 0.01 * stage))
        rows.append(
            {
                "dataset_name": dataset_name,
                "pu_method": "random" if dataset_name == "random" else "method_a",
                "sampling_strategy": "random" if dataset_name == "random" else "topk",
                "classifier": classifier_name,
                "feature_set": "all",
                "fold_id": fold_id,
                "stage": stage,
                "stage_size": stage * 10,
                "seed": 11 + fold_id,
                "train_rows": 100,
                "val_rows": 20,
                "epoch_time_sec": 0.1 * stage,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_accuracy": 0.60 + 0.10 * stage,
                "val_accuracy": 0.58 + 0.09 * stage,
                "train_mcc": train_mcc,
                "val_mcc": val_mcc,
                "train_pr_auc": 0.70 + 0.05 * stage,
                "val_pr_auc": 0.68 + 0.04 * stage,
                "train_roc_auc": 0.72 + 0.05 * stage,
                "val_roc_auc": 0.70 + 0.04 * stage,
            }
        )
    return rows


def main() -> None:
    """Run a compact stage-history aggregation smoke test."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        run_dir = tmp_path / "fixed_stage_validation"
        original_argv = sys.argv[:]
        try:
            sys.argv = ["stage_history_summary.py", "--run-dir", str(run_dir)]
            parsed_defaults = summary_module.parse_args()
            assert parsed_defaults.classifiers == ["logistic", "complement_nb", "random_forest"]

            sys.argv = ["stage_history_summary.py", "--run-dir", str(run_dir), "--classifiers", "xgboost"]
            parsed_xgboost = summary_module.parse_args()
            assert parsed_xgboost.classifiers == ["xgboost"]
        finally:
            sys.argv = original_argv

        classifiers = ["logistic", "complement_nb", "random_forest", "xgboost"]
        manifest = {"classifier_outputs": {}}

        for classifier_name in classifiers:
            aggregate_dir = run_dir / classifier_name / "aggregate"
            aggregate_dir.mkdir(parents=True, exist_ok=True)
            rows: list[dict[str, object]] = []
            for dataset_name in ["random", "method_a_topk"]:
                for fold_id in [1, 2]:
                    rows.extend(sample_history_rows(classifier_name, dataset_name, fold_id))
            stage_history_path = aggregate_dir / "stage_history.csv"
            pd.DataFrame(rows).to_csv(stage_history_path, index=False, encoding="utf-8-sig")
            manifest["classifier_outputs"][classifier_name] = {
                "stage_outputs": {
                    "stage_history": str(stage_history_path),
                }
            }

        (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        output_dir = tmp_path / "analysis"
        result = summary_module.summarize_stage_histories(
            run_dir=run_dir,
            output_dir=output_dir,
            classifier_names=classifiers,
            include_stage_zero=False,
        )

        assert Path(result["outputs"]["combined_stage_history"]).exists()
        assert Path(result["outputs"]["dataset_stage_model_summary"]).exists()
        assert Path(result["outputs"]["classifier_stage_summary"]).exists()
        assert Path(result["outputs"]["cross_model_dataset_stage_comparison"]).exists()
        assert Path(result["outputs"]["cross_model_stage_comparison"]).exists()

        combined = pd.read_csv(result["outputs"]["combined_stage_history"])
        dataset_stage = pd.read_csv(result["outputs"]["dataset_stage_model_summary"])
        cross_model = pd.read_csv(result["outputs"]["cross_model_dataset_stage_comparison"])

        assert set(combined["stage"]) == {1, 2}
        assert "loss_gap_val_minus_train" in combined.columns
        assert "mcc_gap_train_minus_val" in combined.columns
        assert len(dataset_stage) == 16
        assert "logistic_minus_complement_nb_mcc_gap_train_minus_val_mean" in cross_model.columns
        assert "logistic_minus_random_forest_mcc_gap_train_minus_val_mean" in cross_model.columns
        assert "xgboost_minus_logistic_val_mcc_mean" in cross_model.columns

        print("stage_history_summary: ok")


if __name__ == "__main__":
    main()
