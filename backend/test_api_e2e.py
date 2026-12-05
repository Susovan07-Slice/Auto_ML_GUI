"""End-to-end verification tests for AutoML Studio backend engine & API."""

import io
import json
import sys
import time
import threading
import urllib.request
from pathlib import Path

import pandas as pd
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server  # noqa: E402
from ml_engine import (  # noqa: E402
    MODEL_CATALOG,
    get_sample_dataset,
    prepare_datasets,
    run_automl_benchmark,
    train_single_or_grid_model,
)


def test_engine_single_and_dual_datasets():
    # 1. Single dataset classification + custom params + custom grid
    df_iris, target, _ = get_sample_dataset("iris")
    features = [c for c in df_iris.columns if c != target]
    bundle = prepare_datasets(
        train_df=df_iris,
        test_df=None,
        feature_columns=features,
        target_columns=[target],
        problem_type="classification",
    )
    res_single, pipe_s, _ = train_single_or_grid_model(
        model_id="RandomForestClassifier",
        tuning_mode="single",
        params={"n_estimators": 50, "max_depth": 4},
        param_grid={},
        problem_type="classification",
        data_bundle=bundle,
        preprocessing_cfg={"scaler": "standard"},
    )
    assert res_single["metrics"]["accuracy"] >= 0.85, res_single
    assert res_single["pca_boundary"] is not None

    res_grid, _, _ = train_single_or_grid_model(
        model_id="LogisticRegression",
        tuning_mode="grid",
        params={},
        param_grid={"C": [0.1, 1.0, 10.0], "max_iter": [300]},
        problem_type="classification",
        data_bundle=bundle,
        preprocessing_cfg={"scaler": "standard"},
        cv_folds=3,
    )
    assert len(res_grid["grid_results"]) == 3
    assert res_grid["metrics"]["accuracy"] >= 0.85

    # 2. Dual dataset (Train + Unlabeled Test) on mixed Titanic dataset with missing values
    df_tit, t_col, _ = get_sample_dataset("titanic")
    train_part = df_tit.iloc[:320].copy()
    test_unlabeled = df_tit.iloc[320:].drop(columns=[t_col]).copy()
    t_features = ["pclass", "sex", "age", "fare", "embarked"]
    bundle_dual = prepare_datasets(
        train_df=train_part,
        test_df=test_unlabeled,
        feature_columns=t_features,
        target_columns=[t_col],
        problem_type="classification",
    )
    assert bundle_dual["eval_source"] == "train_validation_split_plus_unlabeled_test_inference"
    summary, _, pred_dfs = run_automl_benchmark(
        model_ids=["LogisticRegression", "RandomForestClassifier", "XGBClassifier", "LGBMClassifier"],
        search_mode="fast",
        problem_type="classification",
        data_bundle=bundle_dual,
        preprocessing_cfg={"scaler": "standard"},
        cv_folds=3,
        include_ensemble=True,
    )
    assert len(summary["leaderboard"]) >= 4
    best_id = summary["best_model_id"]
    assert len(pred_dfs[best_id]) == len(test_unlabeled)
    assert "predicted_target" in pred_dfs[best_id].columns

    # 3. Regression dataset
    df_reg, r_target, _ = get_sample_dataset("diabetes")
    r_features = [c for c in df_reg.columns if c != r_target]
    bundle_reg = prepare_datasets(
        train_df=df_reg,
        test_df=None,
        feature_columns=r_features,
        target_columns=[r_target],
        problem_type="regression",
    )
    reg_summary, _, _ = run_automl_benchmark(
        model_ids=["Ridge", "RandomForestRegressor", "XGBRegressor", "LGBMRegressor"],
        search_mode="fast",
        problem_type="regression",
        data_bundle=bundle_reg,
        preprocessing_cfg={"scaler": "standard"},
        cv_folds=3,
        include_ensemble=True,
    )
    assert reg_summary["leaderboard"][0]["metrics"]["r2"] > 0.2
    assert reg_summary["leaderboard"][0]["metrics"]["adjusted_r2"] is not None

    # 4. Stage-2 iterative auto-refinement on Iris
    refined_summary, _, _ = run_automl_benchmark(
        model_ids=["LogisticRegression", "RandomForestClassifier", "SVC"],
        search_mode="fast",
        problem_type="classification",
        data_bundle=bundle,
        preprocessing_cfg={"scaler": "standard"},
        cv_folds=3,
        include_ensemble=True,
        auto_refine_top=True,
        refine_top_k=2,
        min_good_score=0.6,
        max_tune_rounds=3,
    )
    assert len(refined_summary["auto_refined_ids"]) >= 1
    tuned_entries = [r for r in refined_summary["leaderboard"] if r.get("tuning_report")]
    assert len(tuned_entries) >= 1
    assert len(tuned_entries[0]["tuning_report"]["round_history"]) >= 2
    print("[PASS] ML engine single, dual, custom params, custom grid, Stage-2 iterative auto-tuning, classification & regression")


def test_http_server_e2e():
    config = uvicorn.Config(server.app, host="127.0.0.1", port=8765, log_level="warning")
    srv = uvicorn.Server(config)
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    time.sleep(1.2)

    base = "http://127.0.0.1:8765"
    try:
        # Check SPA HTML served
        with urllib.request.urlopen(f"{base}/") as r:
            html = r.read().decode("utf-8")
            assert "AutoML Workbench" in html

        # Check /api/models
        with urllib.request.urlopen(f"{base}/api/models") as r:
            models_resp = json.loads(r.read().decode("utf-8"))
            assert len(models_resp["classification"]) == 15
            assert len(models_resp["regression"]) == 13

        # Load sample iris via POST
        req = urllib.request.Request(f"{base}/api/datasets/sample/iris?dual_split=true", method="POST")
        with urllib.request.urlopen(req) as r:
            ds_resp = json.loads(r.read().decode("utf-8"))
            assert ds_resp["mode"] == "dual"
            ds_id = ds_resp["dataset_id"]

        # Train custom model
        payload = json.dumps(
            {
                "dataset_id": ds_id,
                "feature_columns": ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"],
                "target_columns": ["species"],
                "problem_type": "classification",
                "model_id": "SVC",
                "tuning_mode": "single",
                "params": {"C": 2.0, "kernel": "rbf", "gamma": "scale"},
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/train/custom",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            custom_resp = json.loads(r.read().decode("utf-8"))
            assert custom_resp["metrics"]["accuracy"] >= 0.85
            run_id = custom_resp["run_id"]

        # Live prediction
        pred_payload = json.dumps(
            {
                "row": {
                    "sepal length (cm)": 5.1,
                    "sepal width (cm)": 3.5,
                    "petal length (cm)": 1.4,
                    "petal width (cm)": 0.2,
                }
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/runs/{run_id}/predict",
            data=pred_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            pred_resp = json.loads(r.read().decode("utf-8"))
            assert pred_resp["prediction"] == "setosa"

        # Download model & predictions
        with urllib.request.urlopen(f"{base}/api/runs/{run_id}/download-model") as r:
            assert len(r.read()) > 100
        with urllib.request.urlopen(f"{base}/api/runs/{run_id}/download-predictions") as r:
            csv_text = r.read().decode("utf-8")
            assert "predicted_target" in csv_text

        # Deep Auto-Tune endpoint (/api/train/autotune)
        tune_payload = json.dumps(
            {
                "dataset_id": ds_id,
                "feature_columns": ["sepal length (cm)", "sepal width (cm)", "petal length (cm)", "petal width (cm)"],
                "target_columns": ["species"],
                "problem_type": "classification",
                "candidate_models": [
                    {
                        "model_id": "SVC",
                        "primary_score": custom_resp["metrics"]["accuracy"],
                        "cv_score": custom_resp["metrics"]["cv_score"],
                        "best_params": custom_resp["best_params"],
                    },
                    {
                        "model_id": "RandomForestClassifier",
                        "primary_score": 0.9,
                        "cv_score": 0.9,
                        "best_params": {},
                    },
                ],
                "top_k": 2,
                "min_good_score": 0.6,
                "max_rounds": 3,
                "cv_folds": 3,
                "include_ensemble": True,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/api/train/autotune",
            data=tune_payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            tune_job_id = json.loads(r.read().decode("utf-8"))["job_id"]

        tune_status = None
        for _ in range(120):
            with urllib.request.urlopen(f"{base}/api/jobs/{tune_job_id}") as r:
                tune_status = json.loads(r.read().decode("utf-8"))
            if tune_status["status"] in ("completed", "failed"):
                break
            time.sleep(0.5)
        assert tune_status and tune_status["status"] == "completed", tune_status
        assert len(tune_status["result"]["leaderboard"]) >= 2
        assert tune_status["result"]["best_params"]

        print("[PASS] HTTP API E2E (SPA, models, dual dataset, custom train, autotune, predict, downloads)")
    finally:
        srv.should_exit = True
        thread.join(timeout=3)


if __name__ == "__main__":
    test_engine_single_and_dual_datasets()
    test_http_server_e2e()

