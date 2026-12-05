---
title: AutoML Workbench
emoji: 📊
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# AutoML Workbench

A complete visual Machine Learning workbench built with **FastAPI + scikit-learn + XGBoost + LightGBM** and **React + Tailwind CSS**.

## Features

1. **Single or Two-Dataset Upload**
   - Upload **1 dataset** (automatic stratified/random train-test split with configurable ratio) or **2 datasets** (separate Train + Test files).
   - Supports `.csv`, `.xlsx`, `.xls`, `.json`, `.txt`, and `.html` tables, plus 5 built-in sample datasets (`Iris`, `Titanic`, `Breast Cancer`, `Wine`, `Diabetes`).
   - Automatically handles labeled test sets (evaluates metrics directly on uploaded test data) and unlabeled test sets (evaluates on validation split and generates downloadable test predictions).
2. **Explicit Output & Feature Column Selection**
   - Specify one or multiple **Output (Target) column(s)** and select exact **Feature columns**.
   - Override inferred **Numerical vs Categorical** column types, missing-value imputation strategies, and feature scaling (`StandardScaler`, `MinMaxScaler`, `None`).
   - Built-in **Exploratory Data Analysis (EDA)** with target distribution, missing value summary, feature histograms, and correlation heatmap.
3. **AutoML: Find Best Model**
   - Benchmarks up to **15 Classification models** and **13 Regression models** + optional **Top-3 Voting Ensemble**.
   - Live progress tracking, ranked leaderboard, and automatic #1 best model selection.
4. **Custom Model & Parameters Studio**
   - Pick any model and tune **your own parameters** using interactive sliders/dropdowns/toggles (**Single Parameter Set**) or run a **Custom GridSearchCV** via form inputs or raw JSON.
5. **Visualizations, Live Inference & Export**
   - Confusion Matrix, ROC Curve, Per-Class Classification Report, Adjusted R² & R² Score, Feature Importance, 2D PCA Decision Boundary, Regression Actual-vs-Predicted & Residual plots.
   - Live single-row prediction playground, downloadable trained pipeline (`.joblib`), and test predictions (`.csv`).

## Running Locally

From the project root:

```powershell
.\backend\env\Scripts\python.exe run_app.py
```

Then open `http://127.0.0.1:8000` in your browser.

## Deploying to Hugging Face Spaces (Docker)

1. Create a new Space on Hugging Face (`sdk: docker`).
2. Add your Space as a git remote and push `main`:
   ```bash
   git remote add hf https://huggingface.co/spaces/<YOUR_USERNAME>/<YOUR_SPACE_NAME>
   git push hf main
   ```
   The included `Dockerfile` exposes port `7860` and serves both the FastAPI backend and built React frontend automatically.
