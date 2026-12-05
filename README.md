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

## Free Cloud Deployment (Render — No Credit Card Needed)

Because Hugging Face Docker/Gradio Spaces now require a paid PRO plan, **Render** is the easiest free option (with `render.yaml` + `Dockerfile` already configured):

1. Go to **https://dashboard.render.com** and sign in with GitHub.
2. Click **New +** → **Blueprint** (or **Web Service**) → select `Susovan07-Slice/Auto_ML_GUI`.
3. Render automatically detects `render.yaml` (`plan: free`, `runtime: docker`) — click **Apply / Create Web Service**.
4. Once built, open your live `https://<service-name>.onrender.com` URL.

> Note: Render Free instances spin down after 15 minutes of inactivity (~30s cold start on first visit) and provide 512 MB RAM, which works smoothly for small-to-medium tabular datasets.

## Deploying with Docker Anywhere

```bash
docker build -t automl-workbench .
docker run -p 7860:7860 automl-workbench
```
