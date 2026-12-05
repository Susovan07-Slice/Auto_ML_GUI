"""
FastAPI Backend for AutoML Studio.
Serves dataset uploads (single or dual), EDA, custom model training,
AutoML best-model search with live progress, live prediction, and artifact downloads.
"""

from __future__ import annotations

import io
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ml_engine import (
    MODEL_CATALOG,
    compute_eda,
    detect_problem_type,
    get_sample_dataset,
    inspect_dataframe,
    prepare_datasets,
    read_dataframe_from_bytes,
    run_automl_benchmark,
    run_deep_autotune,
    train_single_or_grid_model,
)

app = FastAPI(title="AutoML Studio API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory session stores (scoped for local interactive studio usage)
DATASETS: Dict[str, Dict[str, Any]] = {}
JOBS: Dict[str, Dict[str, Any]] = {}
RUNS: Dict[str, Dict[str, Any]] = {}


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------


class EDARequest(BaseModel):
    dataset_id: str
    target_columns: List[str] = Field(default_factory=list)
    feature_columns: List[str] = Field(default_factory=list)
    column_types: Dict[str, str] = Field(default_factory=dict)


class CustomTrainRequest(BaseModel):
    dataset_id: str
    feature_columns: List[str]
    target_columns: List[str]
    problem_type: str = "classification"
    column_types: Dict[str, str] = Field(default_factory=dict)
    num_imputer: str = "median"
    cat_imputer: str = "most_frequent"
    scaler: str = "standard"
    test_size: float = 0.2
    random_state: int = 42
    model_id: str
    tuning_mode: str = "single"  # "single" | "grid"
    params: Dict[str, Any] = Field(default_factory=dict)
    param_grid: Dict[str, Any] = Field(default_factory=dict)
    cv_folds: int = 5
    scoring: Optional[str] = None


class AutoMLRequest(BaseModel):
    dataset_id: str
    feature_columns: List[str]
    target_columns: List[str]
    problem_type: str = "classification"
    column_types: Dict[str, str] = Field(default_factory=dict)
    num_imputer: str = "median"
    cat_imputer: str = "most_frequent"
    scaler: str = "standard"
    test_size: float = 0.2
    random_state: int = 42
    model_ids: List[str] = Field(default_factory=list)
    search_mode: str = "fast"  # "fast" | "tuned"
    cv_folds: int = 5
    scoring: Optional[str] = None
    include_ensemble: bool = True
    auto_refine_top: bool = False
    refine_top_k: int = 3
    min_good_score: Optional[float] = None
    max_tune_rounds: int = 3


class AutoTuneRequest(BaseModel):
    dataset_id: str
    feature_columns: List[str]
    target_columns: List[str]
    problem_type: str = "classification"
    column_types: Dict[str, str] = Field(default_factory=dict)
    num_imputer: str = "median"
    cat_imputer: str = "most_frequent"
    scaler: str = "standard"
    test_size: float = 0.2
    random_state: int = 42
    candidate_models: List[Dict[str, Any]]
    top_k: int = 3
    min_good_score: Optional[float] = None
    max_rounds: int = 3
    cv_folds: int = 5
    scoring: Optional[str] = None
    include_ensemble: bool = True


class PredictRequest(BaseModel):
    row: Dict[str, Any]


# ---------------------------------------------------------------------------
# Health & Catalog Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/models")
def list_models() -> Dict[str, Any]:
    classification = []
    regression = []
    for mid, meta in MODEL_CATALOG.items():
        entry = {"id": mid, **meta}
        if meta["task"] == "classification":
            classification.append(entry)
        else:
            regression.append(entry)
    return {"classification": classification, "regression": regression}


# ---------------------------------------------------------------------------
# Dataset Upload & Sample Endpoints
# ---------------------------------------------------------------------------


@app.post("/api/datasets/upload")
async def upload_datasets(
    train_file: UploadFile = File(...),
    test_file: Optional[UploadFile] = File(None),
) -> Dict[str, Any]:
    try:
        train_bytes = await train_file.read()
        train_df = read_dataframe_from_bytes(train_file.filename or "train.csv", train_bytes)
        if train_df.empty:
            raise ValueError("Uploaded primary dataset is empty.")

        test_df = None
        test_info = None
        if test_file is not None and test_file.filename:
            test_bytes = await test_file.read()
            test_df = read_dataframe_from_bytes(test_file.filename, test_bytes)
            if test_df.empty:
                raise ValueError("Uploaded test dataset is empty.")
            test_info = inspect_dataframe(test_df)

        dataset_id = str(uuid.uuid4())[:12]
        train_info = inspect_dataframe(train_df)

        # Guess default target as the last column
        default_target = [str(train_df.columns[-1])]
        suggested_problem = detect_problem_type(train_df, default_target)

        DATASETS[dataset_id] = {
            "train_df": train_df,
            "test_df": test_df,
            "train_filename": train_file.filename,
            "test_filename": test_file.filename if test_file else None,
        }

        return {
            "dataset_id": dataset_id,
            "mode": "dual" if test_df is not None else "single",
            "train_filename": train_file.filename,
            "test_filename": test_file.filename if test_file else None,
            "train_info": train_info,
            "test_info": test_info,
            "suggested_target": default_target,
            "suggested_problem_type": suggested_problem,
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/datasets/sample/{sample_name}")
def load_sample_dataset(sample_name: str, dual_split: bool = False) -> Dict[str, Any]:
    try:
        df, default_target, desc = get_sample_dataset(sample_name)
        train_df = df
        test_df = None
        test_info = None
        if dual_split:
            train_df = df.sample(frac=0.8, random_state=42)
            test_df = df.drop(train_df.index).reset_index(drop=True)
            train_df = train_df.reset_index(drop=True)
            test_info = inspect_dataframe(test_df)

        dataset_id = str(uuid.uuid4())[:12]
        DATASETS[dataset_id] = {
            "train_df": train_df,
            "test_df": test_df,
            "train_filename": f"{sample_name}_train.csv" if dual_split else f"{sample_name}.csv",
            "test_filename": f"{sample_name}_test.csv" if dual_split else None,
        }
        return {
            "dataset_id": dataset_id,
            "mode": "dual" if dual_split else "single",
            "description": desc,
            "train_filename": DATASETS[dataset_id]["train_filename"],
            "test_filename": DATASETS[dataset_id]["test_filename"],
            "train_info": inspect_dataframe(train_df),
            "test_info": test_info,
            "suggested_target": [default_target],
            "suggested_problem_type": detect_problem_type(train_df, [default_target]),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/eda")
def run_eda(req: EDARequest) -> Dict[str, Any]:
    ds = DATASETS.get(req.dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset session not found. Please re-upload.")
    train_df: pd.DataFrame = ds["train_df"]
    feature_cols = req.feature_columns or [
        str(c) for c in train_df.columns if str(c) not in req.target_columns
    ]
    eda = compute_eda(train_df, req.target_columns, feature_cols, req.column_types)
    detected_type = detect_problem_type(train_df, req.target_columns) if req.target_columns else "classification"

    test_df: Optional[pd.DataFrame] = ds.get("test_df")
    dual_status = None
    if test_df is not None:
        missing_features_in_test = [c for c in feature_cols if c not in test_df.columns]
        has_targets_in_test = bool(req.target_columns) and all(c in test_df.columns for c in req.target_columns)
        dual_status = {
            "missing_features_in_test": missing_features_in_test,
            "has_targets_in_test": has_targets_in_test,
        }

    return {
        "detected_problem_type": detected_type,
        "eda": eda,
        "dual_status": dual_status,
    }


# ---------------------------------------------------------------------------
# Custom Model Training Endpoint
# ---------------------------------------------------------------------------


@app.post("/api/train/custom")
def train_custom(req: CustomTrainRequest) -> Dict[str, Any]:
    ds = DATASETS.get(req.dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset session not found. Please re-upload.")

    if req.model_id not in MODEL_CATALOG:
        raise HTTPException(status_code=400, detail=f"Unknown model '{req.model_id}'")

    try:
        data_bundle = prepare_datasets(
            train_df=ds["train_df"],
            test_df=ds.get("test_df"),
            feature_columns=req.feature_columns,
            target_columns=req.target_columns,
            problem_type=req.problem_type,
            test_size=req.test_size,
            random_state=req.random_state,
            column_types=req.column_types,
        )
        prep_cfg = {
            "column_types": req.column_types,
            "num_imputer": req.num_imputer,
            "cat_imputer": req.cat_imputer,
            "scaler": req.scaler,
        }
        result, pipeline, pred_df = train_single_or_grid_model(
            model_id=req.model_id,
            tuning_mode=req.tuning_mode,
            params=req.params,
            param_grid=req.param_grid,
            problem_type=req.problem_type,
            data_bundle=data_bundle,
            preprocessing_cfg=prep_cfg,
            cv_folds=req.cv_folds,
            scoring=req.scoring,
            include_boundary=True,
        )

        run_id = str(uuid.uuid4())[:12]
        RUNS[run_id] = {
            "pipeline": pipeline,
            "pred_df": pred_df,
            "feature_columns": req.feature_columns,
            "target_columns": req.target_columns,
            "problem_type": req.problem_type,
            "label_encoder": data_bundle["label_encoder"],
            "is_multi_output": data_bundle["is_multi_output"],
            "model_name": result["model_name"],
            "result": result,
        }
        result["run_id"] = run_id
        result["eval_source"] = data_bundle["eval_source"]
        result["has_uploaded_test"] = data_bundle["has_uploaded_test"]
        result["has_test_targets"] = data_bundle["has_test_targets"]
        result["train_rows"] = int(len(data_bundle["X_train"]))
        result["test_rows"] = int(len(data_bundle["X_test"]))
        result["feature_columns"] = req.feature_columns
        result["target_columns"] = req.target_columns
        return result
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# AutoML Best Model Finder (Async Job + Live Progress)
# ---------------------------------------------------------------------------


@app.post("/api/train/automl")
def start_automl(req: AutoMLRequest) -> Dict[str, Any]:
    ds = DATASETS.get(req.dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset session not found. Please re-upload.")

    try:
        data_bundle = prepare_datasets(
            train_df=ds["train_df"],
            test_df=ds.get("test_df"),
            feature_columns=req.feature_columns,
            target_columns=req.target_columns,
            problem_type=req.problem_type,
            test_size=req.test_size,
            random_state=req.random_state,
            column_types=req.column_types,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    job_id = str(uuid.uuid4())[:12]
    JOBS[job_id] = {
        "status": "running",
        "completed": 0,
        "total": len(req.model_ids) or 15,
        "current_model": "Initializing pipeline...",
        "partial_results": [],
        "result": None,
        "error": None,
    }

    prep_cfg = {
        "column_types": req.column_types,
        "num_imputer": req.num_imputer,
        "cat_imputer": req.cat_imputer,
        "scaler": req.scaler,
    }

    def _worker():
        try:
            def on_progress(completed: int, total: int, model_name: str, latest: Optional[Dict[str, Any]]):
                JOBS[job_id]["completed"] = completed
                JOBS[job_id]["total"] = total
                JOBS[job_id]["current_model"] = model_name
                if latest is not None:
                    JOBS[job_id]["partial_results"].append(
                        {
                            "model_id": latest["model_id"],
                            "model_name": latest["model_name"],
                            "primary_score": latest["primary_score"],
                            "metrics": latest["metrics"],
                            "train_time_sec": latest["train_time_sec"],
                        }
                    )

            summary, pipelines, pred_dfs = run_automl_benchmark(
                model_ids=req.model_ids,
                search_mode=req.search_mode,
                problem_type=req.problem_type,
                data_bundle=data_bundle,
                preprocessing_cfg=prep_cfg,
                cv_folds=req.cv_folds,
                scoring=req.scoring,
                include_ensemble=req.include_ensemble,
                auto_refine_top=req.auto_refine_top,
                refine_top_k=req.refine_top_k,
                min_good_score=req.min_good_score,
                max_tune_rounds=req.max_tune_rounds,
                progress_callback=on_progress,
            )

            # Register each trained model as a downloadable/predictable run
            model_run_ids: Dict[str, str] = {}
            for entry in summary["leaderboard"]:
                mid = entry["model_id"]
                rid = str(uuid.uuid4())[:12]
                RUNS[rid] = {
                    "pipeline": pipelines[mid],
                    "pred_df": pred_dfs[mid],
                    "feature_columns": req.feature_columns,
                    "target_columns": req.target_columns,
                    "problem_type": req.problem_type,
                    "label_encoder": data_bundle["label_encoder"],
                    "is_multi_output": data_bundle["is_multi_output"],
                    "model_name": entry["model_name"],
                    "result": entry,
                }
                entry["run_id"] = rid
                model_run_ids[mid] = rid

            summary["best_run_id"] = model_run_ids.get(summary["best_model_id"])
            summary["train_rows"] = int(len(data_bundle["X_train"]))
            summary["test_rows"] = int(len(data_bundle["X_test"]))
            summary["feature_columns"] = req.feature_columns
            summary["target_columns"] = req.target_columns

            JOBS[job_id]["result"] = summary
            JOBS[job_id]["status"] = "completed"
        except Exception as exc:
            JOBS[job_id]["error"] = str(exc)
            JOBS[job_id]["status"] = "failed"

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.post("/api/train/autotune")
def start_autotune(req: AutoTuneRequest) -> Dict[str, Any]:
    ds = DATASETS.get(req.dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset session not found. Please re-upload.")

    try:
        data_bundle = prepare_datasets(
            train_df=ds["train_df"],
            test_df=ds.get("test_df"),
            feature_columns=req.feature_columns,
            target_columns=req.target_columns,
            problem_type=req.problem_type,
            test_size=req.test_size,
            random_state=req.random_state,
            column_types=req.column_types,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    job_id = str(uuid.uuid4())[:12]
    JOBS[job_id] = {
        "status": "running",
        "completed": 0,
        "total": req.top_k,
        "current_model": "Preparing iterative parameter auto-tuning...",
        "partial_results": [],
        "result": None,
        "error": None,
    }

    prep_cfg = {
        "column_types": req.column_types,
        "num_imputer": req.num_imputer,
        "cat_imputer": req.cat_imputer,
        "scaler": req.scaler,
    }

    def _worker():
        try:
            def on_progress(completed: int, total: int, model_name: str, latest: Optional[Dict[str, Any]]):
                JOBS[job_id]["completed"] = completed
                JOBS[job_id]["total"] = total
                JOBS[job_id]["current_model"] = model_name
                if latest is not None:
                    JOBS[job_id]["partial_results"].append(
                        {
                            "model_id": latest["model_id"],
                            "model_name": latest["model_name"],
                            "primary_score": latest["primary_score"],
                            "metrics": latest["metrics"],
                            "train_time_sec": latest["train_time_sec"],
                            "tuning_report": latest.get("tuning_report"),
                        }
                    )

            summary, pipelines, pred_dfs = run_deep_autotune(
                candidate_models=req.candidate_models,
                problem_type=req.problem_type,
                data_bundle=data_bundle,
                preprocessing_cfg=prep_cfg,
                top_k=req.top_k,
                min_good_score=req.min_good_score,
                max_rounds=req.max_rounds,
                cv_folds=req.cv_folds,
                scoring=req.scoring,
                include_ensemble=req.include_ensemble,
                progress_callback=on_progress,
            )

            model_run_ids: Dict[str, str] = {}
            for entry in summary["leaderboard"]:
                mid = entry["model_id"]
                rid = str(uuid.uuid4())[:12]
                RUNS[rid] = {
                    "pipeline": pipelines[mid],
                    "pred_df": pred_dfs[mid],
                    "feature_columns": req.feature_columns,
                    "target_columns": req.target_columns,
                    "problem_type": req.problem_type,
                    "label_encoder": data_bundle["label_encoder"],
                    "is_multi_output": data_bundle["is_multi_output"],
                    "model_name": entry["model_name"],
                    "result": entry,
                }
                entry["run_id"] = rid
                model_run_ids[mid] = rid

            summary["best_run_id"] = model_run_ids.get(summary["best_model_id"])
            summary["train_rows"] = int(len(data_bundle["X_train"]))
            summary["test_rows"] = int(len(data_bundle["X_test"]))
            summary["feature_columns"] = req.feature_columns
            summary["target_columns"] = req.target_columns

            JOBS[job_id]["result"] = summary
            JOBS[job_id]["status"] = "completed"
        except Exception as exc:
            JOBS[job_id]["error"] = str(exc)
            JOBS[job_id]["status"] = "failed"

    threading.Thread(target=_worker, daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> Dict[str, Any]:
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


# ---------------------------------------------------------------------------
# Live Prediction & Model/Predictions Export
# ---------------------------------------------------------------------------


@app.post("/api/runs/{run_id}/predict")
def predict_single_row(run_id: str, req: PredictRequest) -> Dict[str, Any]:
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Trained model run not found.")

    try:
        feature_cols: List[str] = run["feature_columns"]
        row_data = {col: [req.row.get(col, None)] for col in feature_cols}
        df_in = pd.DataFrame(row_data)

        pipe = run["pipeline"]
        pred = pipe.predict(df_in)
        le = run["label_encoder"]
        is_multi = run["is_multi_output"]

        if run["problem_type"] == "classification" and le is not None and not is_multi:
            pred_label = str(le.inverse_transform(pred)[0])
        elif is_multi:
            pred_label = [float(x) if isinstance(x, (int, float, np.number)) else str(x) for x in pred[0]]
        else:
            pred_label = round(float(pred[0]), 4)

        probabilities = None
        if run["problem_type"] == "classification" and not is_multi and hasattr(pipe, "predict_proba"):
            try:
                probs = pipe.predict_proba(df_in)[0]
                classes = [str(c) for c in le.classes_] if le is not None else [str(i) for i in range(len(probs))]
                probabilities = [
                    {"label": c, "probability": round(float(p), 4)}
                    for c, p in sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
                ]
            except Exception:
                probabilities = None

        return {
            "prediction": pred_label,
            "probabilities": probabilities,
            "model_name": run["model_name"],
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/runs/{run_id}/download-model")
def download_model(run_id: str):
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Trained model run not found.")

    buf = io.BytesIO()
    joblib.dump(
        {
            "pipeline": run["pipeline"],
            "feature_columns": run["feature_columns"],
            "target_columns": run["target_columns"],
            "problem_type": run["problem_type"],
            "label_encoder": run["label_encoder"],
        },
        buf,
    )
    buf.seek(0)
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in run["model_name"])
    return StreamingResponse(
        buf,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="{safe_name}_model.joblib"'},
    )


@app.get("/api/runs/{run_id}/download-predictions")
def download_predictions(run_id: str):
    run = RUNS.get(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Trained model run not found.")
    pred_df: pd.DataFrame = run["pred_df"]
    csv_bytes = pred_df.to_csv(index=False).encode("utf-8")
    return StreamingResponse(
        io.BytesIO(csv_bytes),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="predictions_{run_id}.csv"'},
    )


# ---------------------------------------------------------------------------
# Serve Built Frontend (SPA)
# ---------------------------------------------------------------------------

FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API route not found")
        target = FRONTEND_DIST / full_path
        if target.is_file():
            return FileResponse(str(target))
        return FileResponse(str(FRONTEND_DIST / "index.html"))

