"""
AutoML Studio Core Engine.
Handles dataset loading, schema inspection, EDA, preprocessing without leakage,
15+ classification & 13+ regression models, custom hyperparameter tuning,
AutoML best-model search, ensemble voting, 2D PCA decision boundaries, and export.
"""

from __future__ import annotations

import ast
import io
import math
import time
import uuid
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_iris,
    load_wine,
)
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.ensemble import (
    AdaBoostClassifier,
    AdaBoostRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    VotingClassifier,
    VotingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
    RidgeClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.multioutput import MultiOutputClassifier, MultiOutputRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")

MAX_CATEGORIES_OHE = 50


# ---------------------------------------------------------------------------
# File Loading & Sample Datasets
# ---------------------------------------------------------------------------


def read_dataframe_from_bytes(filename: str, raw_bytes: bytes) -> pd.DataFrame:
    """Read an uploaded dataset file into a pandas DataFrame."""
    ext = Path(filename).suffix.lower()
    buf = io.BytesIO(raw_bytes)
    if ext in [".csv", ".txt"]:
        try:
            return pd.read_csv(buf, sep=None, engine="python")
        except Exception:
            buf.seek(0)
            return pd.read_csv(buf)
    if ext in [".xlsx", ".xls"]:
        return pd.read_excel(buf)
    if ext == ".json":
        return pd.read_json(buf)
    if ext in [".html", ".htm"]:
        tables = pd.read_html(buf)
        if not tables:
            raise ValueError("No HTML tables found in uploaded file.")
        return tables[0]
    raise ValueError(
        f"Unsupported file extension '{ext}'. Supported formats: .csv, .txt, .xlsx, .xls, .json, .html"
    )


def get_sample_dataset(name: str) -> Tuple[pd.DataFrame, str, str]:
    """Return (DataFrame, default_target, description) for built-in sample datasets."""
    key = name.lower().strip()
    if key == "iris":
        data = load_iris(as_frame=True)
        df = data.frame.copy()
        target_names = {i: n for i, n in enumerate(data.target_names)}
        df["species"] = df["target"].map(target_names)
        df = df.drop(columns=["target"])
        return df, "species", "Classic 3-class flower classification (150 rows, 4 features)"
    if key == "breast_cancer":
        data = load_breast_cancer(as_frame=True)
        df = data.frame.copy()
        df["diagnosis"] = df["target"].map({0: "malignant", 1: "benign"})
        df = df.drop(columns=["target"])
        return df, "diagnosis", "Wisconsin breast cancer binary classification (569 rows, 30 features)"
    if key == "wine":
        data = load_wine(as_frame=True)
        df = data.frame.copy()
        df["cultivar"] = df["target"].map({i: f"class_{i}" for i in range(3)})
        df = df.drop(columns=["target"])
        return df, "cultivar", "Wine chemical analysis 3-class classification (178 rows, 13 features)"
    if key == "diabetes":
        data = load_diabetes(as_frame=True)
        df = data.frame.copy()
        df = df.rename(columns={"target": "disease_progression"})
        return df, "disease_progression", "Diabetes progression regression dataset (442 rows, 10 features)"
    if key == "titanic":
        rng = np.random.default_rng(42)
        n = 420
        pclass = rng.choice([1, 2, 3], size=n, p=[0.24, 0.22, 0.54])
        sex = rng.choice(["male", "female"], size=n, p=[0.62, 0.38])
        age = np.round(np.clip(rng.normal(29.5, 13.0, size=n), 1, 78), 1)
        age[rng.random(n) < 0.12] = np.nan
        sibsp = rng.choice([0, 1, 2, 3], size=n, p=[0.68, 0.23, 0.06, 0.03])
        fare = np.round(
            np.where(pclass == 1, rng.gamma(4, 20, n), np.where(pclass == 2, rng.gamma(3, 8, n), rng.gamma(2, 6, n))),
            2,
        )
        embarked = rng.choice(["S", "C", "Q", None], size=n, p=[0.7, 0.19, 0.09, 0.02])
        logit = (
            -1.1
            + 2.1 * (sex == "female").astype(float)
            + 1.0 * (pclass == 1).astype(float)
            + 0.4 * (pclass == 2).astype(float)
            - 0.025 * np.nan_to_num(age, nan=29.0)
            + 0.004 * fare
        )
        prob = 1 / (1 + np.exp(-logit))
        survived = rng.binomial(1, prob)
        df = pd.DataFrame(
            {
                "pclass": pclass,
                "sex": sex,
                "age": age,
                "sibsp": sibsp,
                "fare": fare,
                "embarked": embarked,
                "survived": np.where(survived == 1, "yes", "no"),
            }
        )
        return df, "survived", "Mixed numeric & categorical passenger survival dataset with missing values (420 rows)"
    raise ValueError(f"Unknown sample dataset '{name}'")


# ---------------------------------------------------------------------------
# Schema Inspection & Problem Type Detection
# ---------------------------------------------------------------------------


def _safe_json_val(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        if math.isnan(v) or math.isinf(v):
            return None
        return round(float(v), 6)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    return str(v) if not isinstance(v, (str, int, float, bool)) else v


def inspect_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """Return column metadata, preview rows, and dataset statistics."""
    cols_info = []
    for col in df.columns:
        s = df[col]
        is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        missing = int(s.isna().sum())
        samples = [_safe_json_val(x) for x in s.dropna().head(4).tolist()]
        cols_info.append(
            {
                "name": str(col),
                "dtype": str(s.dtype),
                "inferred_type": "numerical" if is_num else "categorical",
                "missing_count": missing,
                "missing_pct": round(100.0 * missing / max(len(df), 1), 2),
                "unique_count": int(s.nunique(dropna=True)),
                "sample_values": samples,
            }
        )

    preview_rows = []
    for _, row in df.head(15).iterrows():
        preview_rows.append({str(k): _safe_json_val(v) for k, v in row.items()})

    return {
        "rows": int(df.shape[0]),
        "columns_count": int(df.shape[1]),
        "columns": cols_info,
        "preview": preview_rows,
        "total_missing": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def detect_problem_type(df: pd.DataFrame, target_columns: List[str]) -> str:
    """Heuristically detect 'classification' or 'regression' from target column(s)."""
    if not target_columns:
        return "classification"
    col = target_columns[0]
    if col not in df.columns:
        return "classification"
    s = df[col].dropna()
    if s.empty:
        return "classification"
    if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return "classification"
    nunique = int(s.nunique())
    is_integer_like = np.all(np.isclose(s.to_numpy(dtype=float) % 1, 0))
    if nunique <= 15 and (is_integer_like or nunique / max(len(s), 1) < 0.05):
        return "classification"
    return "regression"


# ---------------------------------------------------------------------------
# Exploratory Data Analysis (EDA)
# ---------------------------------------------------------------------------


def compute_eda(
    df: pd.DataFrame,
    target_columns: List[str],
    feature_columns: List[str],
    column_types: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Generate structured EDA payload for white-theme visualization charts."""
    col_types = column_types or {}
    used_cols = [c for c in feature_columns if c in df.columns]
    num_cols = []
    cat_cols = []
    for c in used_cols:
        t = col_types.get(c)
        if t == "numerical":
            num_cols.append(c)
        elif t == "categorical":
            cat_cols.append(c)
        elif pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):
            num_cols.append(c)
        else:
            cat_cols.append(c)

    # Target distribution
    target_dist = []
    if target_columns and target_columns[0] in df.columns:
        t_col = target_columns[0]
        ts = df[t_col].dropna()
        prob_type = detect_problem_type(df, target_columns)
        if prob_type == "classification" or not pd.api.types.is_numeric_dtype(ts):
            vc = ts.astype(str).value_counts().head(20)
            target_dist = [{"label": k, "count": int(v)} for k, v in vc.items()]
        else:
            counts, edges = np.histogram(ts.to_numpy(dtype=float), bins=min(15, max(5, ts.nunique())))
            target_dist = [
                {
                    "label": f"{edges[i]:.2g}–{edges[i+1]:.2g}",
                    "count": int(counts[i]),
                }
                for i in range(len(counts))
            ]

    # Missing values
    missing_summary = [
        {
            "column": str(c),
            "missing": int(df[c].isna().sum()),
            "pct": round(100.0 * float(df[c].isna().sum()) / max(len(df), 1), 2),
        }
        for c in df.columns
        if df[c].isna().sum() > 0
    ]

    # Numeric summary stats + histograms (up to 8 features)
    numeric_stats = []
    histograms = {}
    for c in num_cols[:12]:
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if s.empty:
            continue
        numeric_stats.append(
            {
                "column": c,
                "count": int(len(s)),
                "mean": _safe_json_val(s.mean()),
                "std": _safe_json_val(s.std()),
                "min": _safe_json_val(s.min()),
                "median": _safe_json_val(s.median()),
                "max": _safe_json_val(s.max()),
            }
        )
        if len(histograms) < 6:
            counts, edges = np.histogram(s.to_numpy(dtype=float), bins=10)
            histograms[c] = [
                {"bin": f"{edges[i]:.2g}", "count": int(counts[i])}
                for i in range(len(counts))
            ]

    # Categorical summaries (up to 6 features)
    categorical_bars = {}
    for c in cat_cols[:6]:
        vc = df[c].dropna().astype(str).value_counts().head(8)
        categorical_bars[c] = [{"category": k, "count": int(v)} for k, v in vc.items()]

    # Correlation matrix (up to 12 numeric columns)
    corr_cols = num_cols[:12]
    correlation = None
    if len(corr_cols) >= 2:
        corr_df = df[corr_cols].apply(pd.to_numeric, errors="coerce").corr().fillna(0.0)
        correlation = {
            "columns": corr_cols,
            "matrix": [[round(float(v), 3) for v in row] for row in corr_df.to_numpy()],
        }

    return {
        "numerical_columns": num_cols,
        "categorical_columns": cat_cols,
        "target_distribution": target_dist,
        "missing_summary": missing_summary,
        "numeric_stats": numeric_stats,
        "histograms": histograms,
        "categorical_bars": categorical_bars,
        "correlation": correlation,
    }


# ---------------------------------------------------------------------------
# Model Catalog & Hyperparameter Schemas
# ---------------------------------------------------------------------------


MODEL_CATALOG: Dict[str, Dict[str, Any]] = {
    # ---------------- CLASSIFICATION (15 Models) ----------------
    "LogisticRegression": {
        "name": "Logistic Regression",
        "task": "classification",
        "category": "Linear",
        "description": "Fast, interpretable linear classifier with L2 regularization.",
        "supports_proba": True,
        "grid_default": {
            "C": [0.01, 0.1, 1.0, 10.0],
            "solver": ["lbfgs", "liblinear"],
            "max_iter": [500],
        },
        "fast_grid": {"C": [0.1, 1.0, 10.0], "max_iter": [500]},
        "params": [
            {"name": "C", "label": "Regularization (C)", "type": "float", "default": 1.0, "min": 0.001, "max": 100.0, "step": 0.1, "description": "Inverse regularization strength; smaller values specify stronger regularization."},
            {"name": "solver", "label": "Solver", "type": "select", "default": "lbfgs", "options": ["lbfgs", "liblinear", "saga", "newton-cg"], "description": "Optimization algorithm."},
            {"name": "max_iter", "label": "Max Iterations", "type": "int", "default": 500, "min": 100, "max": 3000, "step": 100, "description": "Maximum iterations for solver convergence."},
        ],
    },
    "RidgeClassifier": {
        "name": "Ridge Classifier",
        "task": "classification",
        "category": "Linear",
        "description": "L2-regularized linear classifier converting targets to {-1, 1}.",
        "supports_proba": False,
        "grid_default": {
            "alpha": [0.1, 1.0, 10.0, 100.0],
            "solver": ["auto", "svd", "cholesky"],
        },
        "fast_grid": {"alpha": [0.1, 1.0, 10.0]},
        "params": [
            {"name": "alpha", "label": "Alpha (Regularization)", "type": "float", "default": 1.0, "min": 0.01, "max": 200.0, "step": 0.5, "description": "Regularization strength."},
            {"name": "solver", "label": "Solver", "type": "select", "default": "auto", "options": ["auto", "svd", "cholesky", "lsqr", "sag"], "description": "Solver used in computational routines."},
        ],
    },
    "SVC": {
        "name": "Support Vector Classifier (SVC)",
        "task": "classification",
        "category": "SVM",
        "description": "Kernel-based maximum-margin classifier great for non-linear boundaries.",
        "supports_proba": True,
        "grid_default": {
            "C": [0.1, 1.0, 10.0],
            "kernel": ["linear", "rbf"],
            "gamma": ["scale", "auto"],
            "probability": [True],
        },
        "fast_grid": {"C": [0.5, 1.0, 5.0], "kernel": ["rbf", "linear"], "probability": [True]},
        "params": [
            {"name": "C", "label": "Penalty (C)", "type": "float", "default": 1.0, "min": 0.01, "max": 100.0, "step": 0.5, "description": "Regularization parameter."},
            {"name": "kernel", "label": "Kernel", "type": "select", "default": "rbf", "options": ["rbf", "linear", "poly", "sigmoid"], "description": "Kernel type for decision boundary."},
            {"name": "gamma", "label": "Gamma", "type": "select", "default": "scale", "options": ["scale", "auto"], "description": "Kernel coefficient."},
            {"name": "degree", "label": "Poly Degree", "type": "int", "default": 3, "min": 2, "max": 6, "step": 1, "description": "Degree when kernel='poly'."},
        ],
    },
    "DecisionTreeClassifier": {
        "name": "Decision Tree Classifier",
        "task": "classification",
        "category": "Tree-Based",
        "description": "Interpretable single-tree rule learner.",
        "supports_proba": True,
        "grid_default": {
            "criterion": ["gini", "entropy"],
            "max_depth": [None, 10, 20, 30],
            "min_samples_split": [2, 5, 10],
        },
        "fast_grid": {"criterion": ["gini", "entropy"], "max_depth": [None, 6, 12]},
        "params": [
            {"name": "criterion", "label": "Split Criterion", "type": "select", "default": "gini", "options": ["gini", "entropy", "log_loss"], "description": "Function to measure split quality."},
            {"name": "max_depth", "label": "Max Depth (0 = None)", "type": "int_nullable", "default": None, "min": 1, "max": 50, "step": 1, "description": "Maximum depth of the tree."},
            {"name": "min_samples_split", "label": "Min Samples Split", "type": "int", "default": 2, "min": 2, "max": 30, "step": 1, "description": "Minimum samples required to split a node."},
            {"name": "min_samples_leaf", "label": "Min Samples Leaf", "type": "int", "default": 1, "min": 1, "max": 20, "step": 1, "description": "Minimum samples required at a leaf node."},
        ],
    },
    "RandomForestClassifier": {
        "name": "Random Forest Classifier",
        "task": "classification",
        "category": "Tree-Based",
        "description": "Bagged ensemble of decision trees offering high accuracy & low variance.",
        "supports_proba": True,
        "grid_default": {
            "n_estimators": [50, 100, 200],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5, 10],
        },
        "fast_grid": {"n_estimators": [80, 150], "max_depth": [None, 12]},
        "params": [
            {"name": "n_estimators", "label": "Number of Trees", "type": "int", "default": 100, "min": 10, "max": 500, "step": 10, "description": "Number of trees in the forest."},
            {"name": "max_depth", "label": "Max Depth (None = unlimited)", "type": "int_nullable", "default": None, "min": 1, "max": 50, "step": 1, "description": "Max depth of each tree."},
            {"name": "min_samples_split", "label": "Min Samples Split", "type": "int", "default": 2, "min": 2, "max": 30, "step": 1, "description": "Minimum samples to split an internal node."},
            {"name": "criterion", "label": "Criterion", "type": "select", "default": "gini", "options": ["gini", "entropy", "log_loss"], "description": "Split quality criterion."},
        ],
    },
    "ExtraTreesClassifier": {
        "name": "Extra Trees Classifier",
        "task": "classification",
        "category": "Tree-Based",
        "description": "Extremely randomized trees with fast training and strong generalization.",
        "supports_proba": True,
        "grid_default": {
            "n_estimators": [50, 100, 200],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5, 10],
        },
        "fast_grid": {"n_estimators": [80, 150], "max_depth": [None, 12]},
        "params": [
            {"name": "n_estimators", "label": "Number of Trees", "type": "int", "default": 100, "min": 10, "max": 500, "step": 10, "description": "Number of trees."},
            {"name": "max_depth", "label": "Max Depth", "type": "int_nullable", "default": None, "min": 1, "max": 50, "step": 1, "description": "Maximum tree depth."},
            {"name": "min_samples_split", "label": "Min Samples Split", "type": "int", "default": 2, "min": 2, "max": 30, "step": 1, "description": "Minimum samples to split a node."},
        ],
    },
    "GradientBoostingClassifier": {
        "name": "Gradient Boosting Classifier",
        "task": "classification",
        "category": "Boosting",
        "description": "Sequential additive tree booster from scikit-learn.",
        "supports_proba": True,
        "grid_default": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.01, 0.1, 0.2],
            "max_depth": [3, 5, 7],
        },
        "fast_grid": {"n_estimators": [80, 150], "learning_rate": [0.05, 0.1], "max_depth": [3, 5]},
        "params": [
            {"name": "n_estimators", "label": "Boosting Stages", "type": "int", "default": 100, "min": 10, "max": 500, "step": 10, "description": "Number of boosting stages."},
            {"name": "learning_rate", "label": "Learning Rate", "type": "float", "default": 0.1, "min": 0.005, "max": 1.0, "step": 0.01, "description": "Shrinks contribution of each tree."},
            {"name": "max_depth", "label": "Max Depth", "type": "int", "default": 3, "min": 1, "max": 15, "step": 1, "description": "Max depth of individual estimators."},
            {"name": "subsample", "label": "Subsample", "type": "float", "default": 1.0, "min": 0.3, "max": 1.0, "step": 0.1, "description": "Fraction of samples used per base learner."},
        ],
    },
    "AdaBoostClassifier": {
        "name": "AdaBoost Classifier",
        "task": "classification",
        "category": "Boosting",
        "description": "Adaptive boosting focusing on previously misclassified instances.",
        "supports_proba": True,
        "grid_default": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.01, 0.1, 1.0],
        },
        "fast_grid": {"n_estimators": [50, 100], "learning_rate": [0.1, 1.0]},
        "params": [
            {"name": "n_estimators", "label": "Estimators", "type": "int", "default": 100, "min": 10, "max": 500, "step": 10, "description": "Max estimators at which boosting terminates."},
            {"name": "learning_rate", "label": "Learning Rate", "type": "float", "default": 1.0, "min": 0.01, "max": 2.0, "step": 0.05, "description": "Weight applied to each classifier."},
        ],
    },
    "XGBClassifier": {
        "name": "XGBoost Classifier",
        "task": "classification",
        "category": "Boosting",
        "description": "High-performance regularized gradient boosting engine.",
        "supports_proba": True,
        "grid_default": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.01, 0.1, 0.2],
            "max_depth": [3, 5, 7],
            "eval_metric": ["logloss"],
        },
        "fast_grid": {"n_estimators": [100, 150], "learning_rate": [0.05, 0.1], "max_depth": [3, 5], "eval_metric": ["logloss"]},
        "params": [
            {"name": "n_estimators", "label": "Number of Trees", "type": "int", "default": 100, "min": 10, "max": 600, "step": 10, "description": "Number of gradient boosted trees."},
            {"name": "learning_rate", "label": "Learning Rate (eta)", "type": "float", "default": 0.1, "min": 0.005, "max": 1.0, "step": 0.01, "description": "Step size shrinkage."},
            {"name": "max_depth", "label": "Max Depth", "type": "int", "default": 5, "min": 1, "max": 15, "step": 1, "description": "Maximum tree depth for base learners."},
            {"name": "subsample", "label": "Subsample Ratio", "type": "float", "default": 1.0, "min": 0.3, "max": 1.0, "step": 0.1, "description": "Subsample ratio of training instances."},
            {"name": "colsample_bytree", "label": "Colsample ByTree", "type": "float", "default": 1.0, "min": 0.3, "max": 1.0, "step": 0.1, "description": "Subsample ratio of columns per tree."},
        ],
    },
    "LGBMClassifier": {
        "name": "LightGBM Classifier",
        "task": "classification",
        "category": "Boosting",
        "description": "Fast histogram-based leaf-wise gradient boosting.",
        "supports_proba": True,
        "grid_default": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.01, 0.1, 0.2],
            "num_leaves": [31, 50, 100],
            "verbose": [-1],
        },
        "fast_grid": {"n_estimators": [100, 150], "learning_rate": [0.05, 0.1], "num_leaves": [31, 50], "verbose": [-1]},
        "params": [
            {"name": "n_estimators", "label": "Number of Trees", "type": "int", "default": 100, "min": 10, "max": 600, "step": 10, "description": "Number of boosted trees to fit."},
            {"name": "learning_rate", "label": "Learning Rate", "type": "float", "default": 0.1, "min": 0.005, "max": 1.0, "step": 0.01, "description": "Boosting learning rate."},
            {"name": "num_leaves", "label": "Num Leaves", "type": "int", "default": 31, "min": 7, "max": 255, "step": 4, "description": "Max tree leaves for base learners."},
            {"name": "max_depth", "label": "Max Depth (-1 = unlimited)", "type": "int", "default": -1, "min": -1, "max": 20, "step": 1, "description": "Max tree depth."},
        ],
    },
    "KNeighborsClassifier": {
        "name": "K-Nearest Neighbors (KNN)",
        "task": "classification",
        "category": "Neighbors",
        "description": "Distance-based instance classifier using K nearest neighbors.",
        "supports_proba": True,
        "grid_default": {
            "n_neighbors": [3, 5, 7, 9],
            "weights": ["uniform", "distance"],
            "p": [1, 2],
        },
        "fast_grid": {"n_neighbors": [3, 5, 7], "weights": ["uniform", "distance"]},
        "params": [
            {"name": "n_neighbors", "label": "Neighbors (K)", "type": "int", "default": 5, "min": 1, "max": 50, "step": 1, "description": "Number of neighbors to use."},
            {"name": "weights", "label": "Weights", "type": "select", "default": "uniform", "options": ["uniform", "distance"], "description": "Weight function used in prediction."},
            {"name": "p", "label": "Minkowski Power (p)", "type": "select", "default": 2, "options": [1, 2], "description": "1 = Manhattan distance, 2 = Euclidean distance."},
        ],
    },
    "GaussianNB": {
        "name": "Gaussian Naive Bayes",
        "task": "classification",
        "category": "Probabilistic",
        "description": "Fast probabilistic classifier assuming Gaussian feature distributions.",
        "supports_proba": True,
        "grid_default": {"var_smoothing": [1e-9, 1e-8, 1e-7]},
        "fast_grid": {"var_smoothing": [1e-9, 1e-7]},
        "params": [
            {"name": "var_smoothing", "label": "Var Smoothing", "type": "float", "default": 1e-9, "min": 1e-12, "max": 1e-2, "step": 1e-8, "description": "Portion of largest variance added for stability."},
        ],
    },
    "LinearDiscriminantAnalysis": {
        "name": "Linear Discriminant Analysis (LDA)",
        "task": "classification",
        "category": "Discriminant",
        "description": "Classic linear decision boundary classifier maximizing class separability.",
        "supports_proba": True,
        "grid_default": {"solver": ["svd", "lsqr"]},
        "fast_grid": {"solver": ["svd", "lsqr"]},
        "params": [
            {"name": "solver", "label": "Solver", "type": "select", "default": "svd", "options": ["svd", "lsqr", "eigen"], "description": "Solver algorithm."},
        ],
    },
    "QuadraticDiscriminantAnalysis": {
        "name": "Quadratic Discriminant Analysis (QDA)",
        "task": "classification",
        "category": "Discriminant",
        "description": "Classifier with quadratic decision boundaries per class.",
        "supports_proba": True,
        "grid_default": {"reg_param": [0.0, 0.1, 0.5, 0.9]},
        "fast_grid": {"reg_param": [0.0, 0.1, 0.5]},
        "params": [
            {"name": "reg_param", "label": "Regularization (reg_param)", "type": "float", "default": 0.1, "min": 0.0, "max": 1.0, "step": 0.05, "description": "Regularizes per-class covariance estimates."},
        ],
    },
    "MLPClassifier": {
        "name": "Neural Network (MLP Classifier)",
        "task": "classification",
        "category": "Neural Network",
        "description": "Multi-layer perceptron neural network with backpropagation.",
        "supports_proba": True,
        "grid_default": {
            "hidden_layer_sizes": [(50,), (100,), (50, 50)],
            "activation": ["tanh", "relu"],
            "alpha": [0.0001, 0.05],
            "learning_rate": ["constant", "adaptive"],
            "max_iter": [500],
        },
        "fast_grid": {"hidden_layer_sizes": [(64,), (64, 32)], "activation": ["relu"], "max_iter": [400]},
        "params": [
            {"name": "hidden_layer_sizes", "label": "Hidden Layers", "type": "select_tuple", "default": "(100,)", "options": ["(50,)", "(100,)", "(64, 32)", "(128, 64)", "(50, 50, 25)"], "description": "Neurons per hidden layer."},
            {"name": "activation", "label": "Activation", "type": "select", "default": "relu", "options": ["relu", "tanh", "logistic"], "description": "Hidden layer activation function."},
            {"name": "alpha", "label": "L2 Penalty (alpha)", "type": "float", "default": 0.0001, "min": 0.00001, "max": 1.0, "step": 0.001, "description": "Strength of L2 regularization."},
            {"name": "learning_rate", "label": "Learning Rate Schedule", "type": "select", "default": "constant", "options": ["constant", "invscaling", "adaptive"], "description": "Schedule for weight updates."},
            {"name": "max_iter", "label": "Max Iterations", "type": "int", "default": 500, "min": 100, "max": 2000, "step": 100, "description": "Maximum training epochs."},
        ],
    },
    # ---------------- REGRESSION (13 Models) ----------------
    "LinearRegression": {
        "name": "Linear Regression",
        "task": "regression",
        "category": "Linear",
        "description": "Ordinary least squares linear regression baseline.",
        "supports_proba": False,
        "grid_default": {"fit_intercept": [True, False]},
        "fast_grid": {"fit_intercept": [True]},
        "params": [
            {"name": "fit_intercept", "label": "Fit Intercept", "type": "bool", "default": True, "description": "Whether to calculate the intercept."},
        ],
    },
    "Ridge": {
        "name": "Ridge Regression",
        "task": "regression",
        "category": "Linear",
        "description": "L2-regularized linear regression preventing overfitting.",
        "supports_proba": False,
        "grid_default": {"alpha": [0.1, 1.0, 10.0, 100.0]},
        "fast_grid": {"alpha": [0.1, 1.0, 10.0]},
        "params": [
            {"name": "alpha", "label": "Alpha", "type": "float", "default": 1.0, "min": 0.001, "max": 200.0, "step": 0.5, "description": "Regularization strength."},
            {"name": "solver", "label": "Solver", "type": "select", "default": "auto", "options": ["auto", "svd", "cholesky", "lsqr"], "description": "Solver routine."},
        ],
    },
    "Lasso": {
        "name": "Lasso Regression",
        "task": "regression",
        "category": "Linear",
        "description": "L1-regularized sparse linear regression performing feature selection.",
        "supports_proba": False,
        "grid_default": {"alpha": [0.01, 0.1, 1.0, 10.0]},
        "fast_grid": {"alpha": [0.01, 0.1, 1.0]},
        "params": [
            {"name": "alpha", "label": "Alpha", "type": "float", "default": 1.0, "min": 0.0001, "max": 100.0, "step": 0.05, "description": "Constant multiplying L1 penalty term."},
            {"name": "max_iter", "label": "Max Iterations", "type": "int", "default": 2000, "min": 500, "max": 10000, "step": 500, "description": "Maximum iterations."},
        ],
    },
    "SVR": {
        "name": "Support Vector Regressor (SVR)",
        "task": "regression",
        "category": "SVM",
        "description": "Epsilon-insensitive kernel regression.",
        "supports_proba": False,
        "grid_default": {"C": [0.1, 1.0, 10.0], "kernel": ["linear", "rbf"], "gamma": ["scale", "auto"]},
        "fast_grid": {"C": [1.0, 10.0], "kernel": ["rbf", "linear"]},
        "params": [
            {"name": "C", "label": "Penalty (C)", "type": "float", "default": 1.0, "min": 0.01, "max": 100.0, "step": 0.5, "description": "Regularization parameter."},
            {"name": "kernel", "label": "Kernel", "type": "select", "default": "rbf", "options": ["rbf", "linear", "poly", "sigmoid"], "description": "Kernel type."},
            {"name": "epsilon", "label": "Epsilon", "type": "float", "default": 0.1, "min": 0.01, "max": 2.0, "step": 0.05, "description": "Epsilon-tube width."},
        ],
    },
    "DecisionTreeRegressor": {
        "name": "Decision Tree Regressor",
        "task": "regression",
        "category": "Tree-Based",
        "description": "Non-linear tree-based regression.",
        "supports_proba": False,
        "grid_default": {"max_depth": [None, 5, 10, 20], "min_samples_split": [2, 5, 10]},
        "fast_grid": {"max_depth": [None, 6, 12]},
        "params": [
            {"name": "criterion", "label": "Criterion", "type": "select", "default": "squared_error", "options": ["squared_error", "friedman_mse", "absolute_error"], "description": "Function to measure split quality."},
            {"name": "max_depth", "label": "Max Depth", "type": "int_nullable", "default": None, "min": 1, "max": 50, "step": 1, "description": "Maximum tree depth."},
            {"name": "min_samples_split", "label": "Min Samples Split", "type": "int", "default": 2, "min": 2, "max": 30, "step": 1, "description": "Min samples to split node."},
        ],
    },
    "RandomForestRegressor": {
        "name": "Random Forest Regressor",
        "task": "regression",
        "category": "Tree-Based",
        "description": "Ensemble of randomized decision trees for robust regression.",
        "supports_proba": False,
        "grid_default": {"n_estimators": [50, 100, 200], "max_depth": [None, 10, 20], "min_samples_split": [2, 5]},
        "fast_grid": {"n_estimators": [80, 150], "max_depth": [None, 12]},
        "params": [
            {"name": "n_estimators", "label": "Number of Trees", "type": "int", "default": 100, "min": 10, "max": 500, "step": 10, "description": "Trees in the forest."},
            {"name": "max_depth", "label": "Max Depth", "type": "int_nullable", "default": None, "min": 1, "max": 50, "step": 1, "description": "Max depth of trees."},
            {"name": "min_samples_split", "label": "Min Samples Split", "type": "int", "default": 2, "min": 2, "max": 30, "step": 1, "description": "Min samples to split."},
        ],
    },
    "ExtraTreesRegressor": {
        "name": "Extra Trees Regressor",
        "task": "regression",
        "category": "Tree-Based",
        "description": "Extremely randomized regression trees.",
        "supports_proba": False,
        "grid_default": {"n_estimators": [50, 100, 200], "max_depth": [None, 10, 20]},
        "fast_grid": {"n_estimators": [80, 150], "max_depth": [None, 12]},
        "params": [
            {"name": "n_estimators", "label": "Number of Trees", "type": "int", "default": 100, "min": 10, "max": 500, "step": 10, "description": "Trees in the ensemble."},
            {"name": "max_depth", "label": "Max Depth", "type": "int_nullable", "default": None, "min": 1, "max": 50, "step": 1, "description": "Max depth."},
            {"name": "min_samples_split", "label": "Min Samples Split", "type": "int", "default": 2, "min": 2, "max": 30, "step": 1, "description": "Min samples to split."},
        ],
    },
    "GradientBoostingRegressor": {
        "name": "Gradient Boosting Regressor",
        "task": "regression",
        "category": "Boosting",
        "description": "Sequential boosted regression trees.",
        "supports_proba": False,
        "grid_default": {"n_estimators": [50, 100, 200], "learning_rate": [0.01, 0.1, 0.2], "max_depth": [3, 5]},
        "fast_grid": {"n_estimators": [80, 150], "learning_rate": [0.05, 0.1], "max_depth": [3, 5]},
        "params": [
            {"name": "n_estimators", "label": "Boosting Stages", "type": "int", "default": 100, "min": 10, "max": 500, "step": 10, "description": "Number of boosting stages."},
            {"name": "learning_rate", "label": "Learning Rate", "type": "float", "default": 0.1, "min": 0.005, "max": 1.0, "step": 0.01, "description": "Learning rate."},
            {"name": "max_depth", "label": "Max Depth", "type": "int", "default": 3, "min": 1, "max": 15, "step": 1, "description": "Max tree depth."},
        ],
    },
    "AdaBoostRegressor": {
        "name": "AdaBoost Regressor",
        "task": "regression",
        "category": "Boosting",
        "description": "Adaptive boosted regression trees.",
        "supports_proba": False,
        "grid_default": {"n_estimators": [50, 100, 200], "learning_rate": [0.05, 0.1, 1.0]},
        "fast_grid": {"n_estimators": [50, 100], "learning_rate": [0.1, 1.0]},
        "params": [
            {"name": "n_estimators", "label": "Estimators", "type": "int", "default": 100, "min": 10, "max": 500, "step": 10, "description": "Max estimators."},
            {"name": "learning_rate", "label": "Learning Rate", "type": "float", "default": 1.0, "min": 0.01, "max": 2.0, "step": 0.05, "description": "Learning rate."},
        ],
    },
    "XGBRegressor": {
        "name": "XGBoost Regressor",
        "task": "regression",
        "category": "Boosting",
        "description": "High-speed regularized gradient boosting regressor.",
        "supports_proba": False,
        "grid_default": {"n_estimators": [50, 100, 200], "learning_rate": [0.01, 0.1, 0.2], "max_depth": [3, 5, 7]},
        "fast_grid": {"n_estimators": [100, 150], "learning_rate": [0.05, 0.1], "max_depth": [3, 5]},
        "params": [
            {"name": "n_estimators", "label": "Number of Trees", "type": "int", "default": 100, "min": 10, "max": 600, "step": 10, "description": "Number of trees."},
            {"name": "learning_rate", "label": "Learning Rate", "type": "float", "default": 0.1, "min": 0.005, "max": 1.0, "step": 0.01, "description": "Step size shrinkage."},
            {"name": "max_depth", "label": "Max Depth", "type": "int", "default": 5, "min": 1, "max": 15, "step": 1, "description": "Max depth."},
            {"name": "subsample", "label": "Subsample", "type": "float", "default": 1.0, "min": 0.3, "max": 1.0, "step": 0.1, "description": "Subsample ratio."},
        ],
    },
    "LGBMRegressor": {
        "name": "LightGBM Regressor",
        "task": "regression",
        "category": "Boosting",
        "description": "Fast histogram-based gradient boosting regressor.",
        "supports_proba": False,
        "grid_default": {"n_estimators": [50, 100, 200], "learning_rate": [0.01, 0.1, 0.2], "num_leaves": [31, 50], "verbose": [-1]},
        "fast_grid": {"n_estimators": [100, 150], "learning_rate": [0.05, 0.1], "num_leaves": [31, 50], "verbose": [-1]},
        "params": [
            {"name": "n_estimators", "label": "Number of Trees", "type": "int", "default": 100, "min": 10, "max": 600, "step": 10, "description": "Number of trees."},
            {"name": "learning_rate", "label": "Learning Rate", "type": "float", "default": 0.1, "min": 0.005, "max": 1.0, "step": 0.01, "description": "Learning rate."},
            {"name": "num_leaves", "label": "Num Leaves", "type": "int", "default": 31, "min": 7, "max": 255, "step": 4, "description": "Max leaves."},
        ],
    },
    "KNeighborsRegressor": {
        "name": "K-Nearest Neighbors Regressor",
        "task": "regression",
        "category": "Neighbors",
        "description": "Local distance-weighted regression.",
        "supports_proba": False,
        "grid_default": {"n_neighbors": [3, 5, 7, 9], "weights": ["uniform", "distance"], "p": [1, 2]},
        "fast_grid": {"n_neighbors": [3, 5, 7], "weights": ["uniform", "distance"]},
        "params": [
            {"name": "n_neighbors", "label": "Neighbors (K)", "type": "int", "default": 5, "min": 1, "max": 50, "step": 1, "description": "Number of neighbors."},
            {"name": "weights", "label": "Weights", "type": "select", "default": "uniform", "options": ["uniform", "distance"], "description": "Weight function."},
            {"name": "p", "label": "Minkowski Power (p)", "type": "select", "default": 2, "options": [1, 2], "description": "1 = Manhattan, 2 = Euclidean."},
        ],
    },
    "MLPRegressor": {
        "name": "Neural Network (MLP Regressor)",
        "task": "regression",
        "category": "Neural Network",
        "description": "Multi-layer perceptron neural network regressor.",
        "supports_proba": False,
        "grid_default": {
            "hidden_layer_sizes": [(50,), (100,), (50, 50)],
            "activation": ["relu", "tanh"],
            "alpha": [0.0001, 0.05],
            "max_iter": [500],
        },
        "fast_grid": {"hidden_layer_sizes": [(64,), (64, 32)], "activation": ["relu"], "max_iter": [400]},
        "params": [
            {"name": "hidden_layer_sizes", "label": "Hidden Layers", "type": "select_tuple", "default": "(100,)", "options": ["(50,)", "(100,)", "(64, 32)", "(128, 64)", "(50, 50, 25)"], "description": "Neurons per layer."},
            {"name": "activation", "label": "Activation", "type": "select", "default": "relu", "options": ["relu", "tanh", "logistic"], "description": "Activation function."},
            {"name": "alpha", "label": "L2 Penalty (alpha)", "type": "float", "default": 0.0001, "min": 0.00001, "max": 1.0, "step": 0.001, "description": "L2 regularization."},
            {"name": "max_iter", "label": "Max Iterations", "type": "int", "default": 500, "min": 100, "max": 2000, "step": 100, "description": "Maximum training epochs."},
        ],
    },
}


def _create_estimator(model_id: str, params: Optional[Dict[str, Any]] = None) -> Any:
    """Instantiate a scikit-learn / XGBoost / LightGBM estimator with safe defaults."""
    p = dict(params or {})

    # Parse tuple strings like "(100,)" for MLP hidden_layer_sizes
    if "hidden_layer_sizes" in p:
        val = p["hidden_layer_sizes"]
        if isinstance(val, str):
            p["hidden_layer_sizes"] = ast.literal_eval(val)
        elif isinstance(val, list):
            p["hidden_layer_sizes"] = tuple(val)

    # Normalize nullable ints where 0 or "" means None
    if "max_depth" in p and p["max_depth"] in (0, "", "None", "none"):
        p["max_depth"] = None

    factories: Dict[str, Callable[..., Any]] = {
        "LogisticRegression": lambda **kw: LogisticRegression(**{"max_iter": 500, **kw}),
        "RidgeClassifier": lambda **kw: RidgeClassifier(**kw),
        "SVC": lambda **kw: SVC(**{"probability": True, "random_state": 42, **kw}),
        "DecisionTreeClassifier": lambda **kw: DecisionTreeClassifier(**{"random_state": 42, **kw}),
        "RandomForestClassifier": lambda **kw: RandomForestClassifier(**{"random_state": 42, "n_jobs": 1, **kw}),
        "ExtraTreesClassifier": lambda **kw: ExtraTreesClassifier(**{"random_state": 42, "n_jobs": 1, **kw}),
        "GradientBoostingClassifier": lambda **kw: GradientBoostingClassifier(**{"random_state": 42, **kw}),
        "AdaBoostClassifier": lambda **kw: AdaBoostClassifier(**{"random_state": 42, **kw}),
        "XGBClassifier": lambda **kw: XGBClassifier(**{"random_state": 42, "eval_metric": "logloss", "n_jobs": 1, **kw}),
        "LGBMClassifier": lambda **kw: LGBMClassifier(**{"random_state": 42, "verbose": -1, "n_jobs": 1, **kw}),
        "KNeighborsClassifier": lambda **kw: KNeighborsClassifier(**kw),
        "GaussianNB": lambda **kw: GaussianNB(**kw),
        "LinearDiscriminantAnalysis": lambda **kw: LinearDiscriminantAnalysis(**kw),
        "QuadraticDiscriminantAnalysis": lambda **kw: QuadraticDiscriminantAnalysis(**kw),
        "MLPClassifier": lambda **kw: MLPClassifier(**{"random_state": 42, "max_iter": 500, **kw}),
        "LinearRegression": lambda **kw: LinearRegression(**kw),
        "Ridge": lambda **kw: Ridge(**{"random_state": 42, **kw}),
        "Lasso": lambda **kw: Lasso(**{"random_state": 42, **kw}),
        "SVR": lambda **kw: SVR(**kw),
        "DecisionTreeRegressor": lambda **kw: DecisionTreeRegressor(**{"random_state": 42, **kw}),
        "RandomForestRegressor": lambda **kw: RandomForestRegressor(**{"random_state": 42, "n_jobs": 1, **kw}),
        "ExtraTreesRegressor": lambda **kw: ExtraTreesRegressor(**{"random_state": 42, "n_jobs": 1, **kw}),
        "GradientBoostingRegressor": lambda **kw: GradientBoostingRegressor(**{"random_state": 42, **kw}),
        "AdaBoostRegressor": lambda **kw: AdaBoostRegressor(**{"random_state": 42, **kw}),
        "XGBRegressor": lambda **kw: XGBRegressor(**{"random_state": 42, "n_jobs": 1, **kw}),
        "LGBMRegressor": lambda **kw: LGBMRegressor(**{"random_state": 42, "verbose": -1, "n_jobs": 1, **kw}),
        "KNeighborsRegressor": lambda **kw: KNeighborsRegressor(**kw),
        "MLPRegressor": lambda **kw: MLPRegressor(**{"random_state": 42, "max_iter": 500, **kw}),
    }
    if model_id not in factories:
        raise ValueError(f"Unknown model '{model_id}'")
    return factories[model_id](**p)


def _normalize_param_grid(raw_grid: Dict[str, Any], is_multi_output: bool = False) -> Dict[str, List[Any]]:
    """Normalize a parameter grid dictionary for GridSearchCV inside a Pipeline."""
    prefix = "model__estimator__" if is_multi_output else "model__"
    normalized: Dict[str, List[Any]] = {}
    for k, v in raw_grid.items():
        vals = v if isinstance(v, list) else [v]
        parsed_vals = []
        for item in vals:
            if k == "hidden_layer_sizes":
                if isinstance(item, str):
                    parsed_vals.append(ast.literal_eval(item))
                elif isinstance(item, list):
                    parsed_vals.append(tuple(item))
                else:
                    parsed_vals.append(item)
            elif k == "max_depth" and item in (0, "", "None", "none"):
                parsed_vals.append(None)
            else:
                parsed_vals.append(item)
        normalized[f"{prefix}{k}"] = parsed_vals
    return normalized


# ---------------------------------------------------------------------------
# Preprocessing & Data Preparation
# ---------------------------------------------------------------------------


def build_preprocessor(
    df_train: pd.DataFrame,
    feature_columns: List[str],
    column_types: Optional[Dict[str, str]] = None,
    num_imputer: str = "median",
    cat_imputer: str = "most_frequent",
    scaler_name: str = "standard",
) -> Tuple[ColumnTransformer, List[str], List[str]]:
    """Build a leakage-free ColumnTransformer for numerical & categorical columns."""
    col_types = column_types or {}
    num_cols: List[str] = []
    cat_cols: List[str] = []

    for col in feature_columns:
        override = col_types.get(col)
        if override == "numerical":
            num_cols.append(col)
        elif override == "categorical":
            cat_cols.append(col)
        elif pd.api.types.is_numeric_dtype(df_train[col]) and not pd.api.types.is_bool_dtype(df_train[col]):
            num_cols.append(col)
        else:
            cat_cols.append(col)

    transformers = []
    if num_cols:
        num_steps: List[Tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy=num_imputer))
        ]
        if scaler_name == "standard":
            num_steps.append(("scaler", StandardScaler()))
        elif scaler_name == "minmax":
            num_steps.append(("scaler", MinMaxScaler()))
        transformers.append(("num", Pipeline(num_steps), num_cols))

    if cat_cols:
        cat_steps: List[Tuple[str, Any]] = [
            ("imputer", SimpleImputer(strategy=cat_imputer, fill_value="missing")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    max_categories=MAX_CATEGORIES_OHE,
                ),
            ),
        ]
        transformers.append(("cat", Pipeline(cat_steps), cat_cols))

    if not transformers:
        raise ValueError("At least one feature column must be selected.")

    return ColumnTransformer(transformers=transformers, remainder="drop"), num_cols, cat_cols


def prepare_datasets(
    train_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame],
    feature_columns: List[str],
    target_columns: List[str],
    problem_type: str,
    test_size: float = 0.2,
    random_state: int = 42,
    column_types: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Validate and split single or dual datasets cleanly."""
    if not target_columns:
        raise ValueError("Please specify at least one output (target) column.")
    if not feature_columns:
        raise ValueError("Please specify at least one feature column.")

    overlap = set(feature_columns).intersection(set(target_columns))
    if overlap:
        raise ValueError(f"Columns cannot be both feature and output: {sorted(overlap)}")

    for col in feature_columns + target_columns:
        if col not in train_df.columns:
            raise ValueError(f"Column '{col}' not found in training dataset.")

    clean_train = train_df.dropna(subset=target_columns).copy()
    if len(clean_train) < 10:
        raise ValueError("Training dataset needs at least 10 non-null target rows.")

    col_types = column_types or {}
    for col in feature_columns:
        t = col_types.get(col)
        if t == "numerical":
            clean_train[col] = pd.to_numeric(clean_train[col], errors="coerce")
        elif t == "categorical" or (not pd.api.types.is_numeric_dtype(clean_train[col])):
            clean_train[col] = clean_train[col].astype(object).where(clean_train[col].notna(), np.nan)

    is_multi_output = len(target_columns) > 1
    label_encoder: Optional[LabelEncoder] = None
    class_names: Optional[List[str]] = None

    if problem_type == "classification":
        if not is_multi_output:
            tcol = target_columns[0]
            label_encoder = LabelEncoder()
            y_all = label_encoder.fit_transform(clean_train[tcol].astype(str))
            class_names = [str(c) for c in label_encoder.classes_]
        else:
            y_all = clean_train[target_columns].to_numpy()
    else:
        y_df = clean_train[target_columns].apply(pd.to_numeric, errors="coerce")
        valid_mask = ~y_df.isna().any(axis=1)
        clean_train = clean_train.loc[valid_mask].copy()
        y_df = y_df.loc[valid_mask]
        y_all = y_df.to_numpy(dtype=float) if is_multi_output else y_df[target_columns[0]].to_numpy(dtype=float)

    X_all = clean_train[feature_columns].copy()

    # Dual dataset mode vs Single dataset mode
    has_uploaded_test = test_df is not None
    has_test_targets = False
    X_inference: Optional[pd.DataFrame] = None
    inference_raw_df: Optional[pd.DataFrame] = None

    if has_uploaded_test and test_df is not None:
        for col in feature_columns:
            if col not in test_df.columns:
                raise ValueError(f"Feature column '{col}' missing in uploaded test dataset.")
        test_copy = test_df.copy()
        for col in feature_columns:
            t = col_types.get(col)
            if t == "numerical":
                test_copy[col] = pd.to_numeric(test_copy[col], errors="coerce")

        has_test_targets = all(tc in test_copy.columns for tc in target_columns)
        if has_test_targets and not test_copy[target_columns].isna().any().any():
            X_train = X_all
            y_train = y_all
            X_test = test_copy[feature_columns].copy()
            if problem_type == "classification" and not is_multi_output and label_encoder is not None:
                # Handle unseen target labels gracefully
                known = set(label_encoder.classes_)
                test_targets_str = test_copy[target_columns[0]].astype(str)
                known_mask = test_targets_str.isin(known)
                if not known_mask.all():
                    test_copy = test_copy.loc[known_mask].copy()
                    X_test = test_copy[feature_columns].copy()
                    test_targets_str = test_targets_str.loc[known_mask]
                y_test = label_encoder.transform(test_targets_str)
            elif problem_type == "classification":
                y_test = test_copy[target_columns].to_numpy()
            else:
                y_test_df = test_copy[target_columns].apply(pd.to_numeric, errors="coerce")
                y_test = (
                    y_test_df.to_numpy(dtype=float)
                    if is_multi_output
                    else y_test_df[target_columns[0]].to_numpy(dtype=float)
                )
            eval_source = "uploaded_test_dataset"
            test_raw_df = test_copy
        else:
            # Uploaded test dataset has no target labels -> split train for validation + predict on test_df
            strat = y_all if (problem_type == "classification" and not is_multi_output and np.min(np.bincount(y_all)) >= 2) else None
            X_train, X_test, y_train, y_test = train_test_split(
                X_all, y_all, test_size=test_size, random_state=random_state, stratify=strat
            )
            eval_source = "train_validation_split_plus_unlabeled_test_inference"
            X_inference = test_copy[feature_columns].copy()
            inference_raw_df = test_copy
            test_raw_df = X_test.copy()
    else:
        strat = None
        if problem_type == "classification" and not is_multi_output:
            counts = np.bincount(y_all)
            if len(counts) > 1 and np.min(counts) >= 2:
                strat = y_all
        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all, test_size=test_size, random_state=random_state, stratify=strat
        )
        eval_source = "train_test_split"
        test_raw_df = X_test.copy()

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "X_inference": X_inference,
        "inference_raw_df": inference_raw_df,
        "test_raw_df": test_raw_df,
        "is_multi_output": is_multi_output,
        "label_encoder": label_encoder,
        "class_names": class_names,
        "eval_source": eval_source,
        "has_uploaded_test": has_uploaded_test,
        "has_test_targets": has_test_targets,
    }


# ---------------------------------------------------------------------------
# Evaluation Metrics & Visualization Payloads
# ---------------------------------------------------------------------------


def _extract_feature_importances(
    pipeline: Pipeline,
    num_cols: List[str],
    cat_cols: List[str],
) -> List[Dict[str, Any]]:
    """Extract feature names and importance scores from fitted pipeline."""
    try:
        preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
        feature_names: List[str] = []
        if num_cols:
            feature_names.extend(num_cols)
        if cat_cols and "cat" in preprocessor.named_transformers_:
            ohe = preprocessor.named_transformers_["cat"].named_steps["encoder"]
            feature_names.extend([str(x) for x in ohe.get_feature_names_out(cat_cols)])

        model = pipeline.named_steps["model"]
        if hasattr(model, "estimators_") and isinstance(model, (MultiOutputClassifier, MultiOutputRegressor)):
            model = model.estimators_[0]

        importances = None
        if hasattr(model, "feature_importances_"):
            importances = np.asarray(model.feature_importances_, dtype=float)
        elif hasattr(model, "coef_"):
            coef = np.asarray(model.coef_, dtype=float)
            importances = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)

        if importances is None or len(importances) != len(feature_names):
            return []

        total = float(np.sum(importances))
        if total > 0:
            importances = importances / total

        pairs = sorted(
            zip(feature_names, importances),
            key=lambda x: x[1],
            reverse=True,
        )[:20]
        return [
            {"feature": name, "importance": round(float(val), 4)}
            for name, val in pairs
        ]
    except Exception:
        return []


def _compute_pca_decision_boundary(
    pipeline: Pipeline,
    model_id: str,
    model_params: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]],
) -> Optional[Dict[str, Any]]:
    """
    Project preprocessed features to 2D via PCA (inspired by decision_boundary_Classification.ipynb)
    and train a lightweight 2D clone of the model to produce a smooth decision boundary mesh.
    """
    try:
        preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
        X_tr_proc = preprocessor.transform(X_train)
        X_te_proc = preprocessor.transform(X_test)
        if X_tr_proc.shape[1] < 2:
            return None

        pca = PCA(n_components=2, random_state=42)
        Z_tr = pca.fit_transform(X_tr_proc)
        Z_te = pca.transform(X_te_proc)

        clf_2d = _create_estimator(model_id, model_params)
        clf_2d.fit(Z_tr, y_train)

        x_min, x_max = float(min(Z_tr[:, 0].min(), Z_te[:, 0].min())), float(max(Z_tr[:, 0].max(), Z_te[:, 0].max()))
        y_min, y_max = float(min(Z_tr[:, 1].min(), Z_te[:, 1].min())), float(max(Z_tr[:, 1].max(), Z_te[:, 1].max()))
        pad_x = max((x_max - x_min) * 0.12, 0.5)
        pad_y = max((y_max - y_min) * 0.12, 0.5)
        x_min, x_max = x_min - pad_x, x_max + pad_x
        y_min, y_max = y_min - pad_y, y_max + pad_y

        grid_res = 36
        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, grid_res),
            np.linspace(y_min, y_max, grid_res),
        )
        grid_preds = clf_2d.predict(np.c_[xx.ravel(), yy.ravel()])
        grid_matrix = grid_preds.reshape(grid_res, grid_res).tolist()

        # Sample up to 250 test points for scatter overlay
        n_pts = min(len(Z_te), 250)
        idx = np.linspace(0, len(Z_te) - 1, n_pts, dtype=int)
        points = []
        for i in idx:
            t_idx = int(y_test[i])
            p_idx = int(y_pred[i])
            points.append(
                {
                    "x": round(float(Z_te[i, 0]), 4),
                    "y": round(float(Z_te[i, 1]), 4),
                    "true_class": class_names[t_idx] if class_names and t_idx < len(class_names) else str(t_idx),
                    "pred_class": class_names[p_idx] if class_names and p_idx < len(class_names) else str(p_idx),
                    "true_idx": t_idx,
                    "pred_idx": p_idx,
                    "correct": t_idx == p_idx,
                }
            )

        return {
            "x_min": round(x_min, 4),
            "x_max": round(x_max, 4),
            "y_min": round(y_min, 4),
            "y_max": round(y_max, 4),
            "grid_res": grid_res,
            "grid": [[int(c) for c in row] for row in grid_matrix],
            "points": points,
            "class_names": class_names or [str(i) for i in sorted(np.unique(y_train).tolist())],
            "explained_variance": [round(float(v) * 100, 1) for v in pca.explained_variance_ratio_],
        }
    except Exception:
        return None


def evaluate_fitted_pipeline(
    pipeline: Pipeline,
    model_id: str,
    model_name: str,
    model_params: Dict[str, Any],
    problem_type: str,
    data_bundle: Dict[str, Any],
    num_cols: List[str],
    cat_cols: List[str],
    cv_score: Optional[float],
    train_time_sec: float,
    best_params: Optional[Dict[str, Any]] = None,
    grid_results: Optional[List[Dict[str, Any]]] = None,
    include_boundary: bool = True,
) -> Dict[str, Any]:
    """Compute comprehensive metrics and chart data for a trained pipeline."""
    X_test = data_bundle["X_test"]
    y_test = data_bundle["y_test"]
    X_train = data_bundle["X_train"]
    y_train = data_bundle["y_train"]
    is_multi = data_bundle["is_multi_output"]
    label_encoder = data_bundle["label_encoder"]
    class_names = data_bundle["class_names"]

    y_pred = pipeline.predict(X_test)
    feature_importance = _extract_feature_importances(pipeline, num_cols, cat_cols)

    if problem_type == "classification":
        if is_multi:
            # Multi-output classification metrics averaged across outputs
            accs = [accuracy_score(y_test[:, i], y_pred[:, i]) for i in range(y_test.shape[1])]
            f1s = [f1_score(y_test[:, i], y_pred[:, i], average="weighted", zero_division=0) for i in range(y_test.shape[1])]
            precs = [precision_score(y_test[:, i], y_pred[:, i], average="weighted", zero_division=0) for i in range(y_test.shape[1])]
            recs = [recall_score(y_test[:, i], y_pred[:, i], average="weighted", zero_division=0) for i in range(y_test.shape[1])]
            metrics = {
                "accuracy": round(float(np.mean(accs)), 4),
                "f1_weighted": round(float(np.mean(f1s)), 4),
                "f1_macro": round(float(np.mean(f1s)), 4),
                "precision_weighted": round(float(np.mean(precs)), 4),
                "recall_weighted": round(float(np.mean(recs)), 4),
                "roc_auc": None,
                "cv_score": round(float(cv_score), 4) if cv_score is not None else None,
            }
            cm_payload = None
            report_rows = []
            roc_payload = None
            boundary_payload = None
        else:
            acc = float(accuracy_score(y_test, y_pred))
            f1_w = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
            f1_m = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
            prec_w = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
            rec_w = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))

            y_prob = None
            if hasattr(pipeline, "predict_proba"):
                try:
                    y_prob = pipeline.predict_proba(X_test)
                except Exception:
                    y_prob = None
            elif hasattr(pipeline, "decision_function"):
                try:
                    y_prob = pipeline.decision_function(X_test)
                except Exception:
                    y_prob = None

            roc_auc = None
            roc_payload = None
            n_classes = len(class_names) if class_names else len(np.unique(y_test))
            if y_prob is not None:
                try:
                    if n_classes == 2:
                        scores = y_prob[:, 1] if (y_prob.ndim == 2 and y_prob.shape[1] >= 2) else y_prob.ravel()
                        roc_auc = float(roc_auc_score(y_test, scores))
                        fpr, tpr, _ = roc_curve(y_test, scores)
                        step = max(1, len(fpr) // 40)
                        roc_payload = {
                            "type": "binary",
                            "auc": round(roc_auc, 4),
                            "points": [
                                {"fpr": round(float(f), 4), "tpr": round(float(t), 4)}
                                for f, t in zip(fpr[::step], tpr[::step])
                            ]
                            + [{"fpr": 1.0, "tpr": 1.0}],
                        }
                    elif y_prob.ndim == 2 and y_prob.shape[1] == n_classes:
                        # Softmax if decision_function was used
                        if y_prob.min() < 0 or not np.allclose(y_prob.sum(axis=1), 1.0, atol=1e-2):
                            exp_p = np.exp(y_prob - np.max(y_prob, axis=1, keepdims=True))
                            y_prob_norm = exp_p / np.sum(exp_p, axis=1, keepdims=True)
                        else:
                            y_prob_norm = y_prob
                        roc_auc = float(roc_auc_score(y_test, y_prob_norm, multi_class="ovr", average="weighted"))
                        curves = []
                        for ci in range(min(n_classes, 6)):
                            y_bin = (y_test == ci).astype(int)
                            if y_bin.sum() > 0 and y_bin.sum() < len(y_bin):
                                fpr, tpr, _ = roc_curve(y_bin, y_prob_norm[:, ci])
                                step = max(1, len(fpr) // 25)
                                curves.append(
                                    {
                                        "label": class_names[ci] if class_names else str(ci),
                                        "points": [
                                            {"fpr": round(float(f), 4), "tpr": round(float(t), 4)}
                                            for f, t in zip(fpr[::step], tpr[::step])
                                        ]
                                        + [{"fpr": 1.0, "tpr": 1.0}],
                                    }
                                )
                        roc_payload = {"type": "multiclass", "auc": round(roc_auc, 4), "curves": curves}
                except Exception:
                    roc_auc = None

            metrics = {
                "accuracy": round(acc, 4),
                "f1_weighted": round(f1_w, 4),
                "f1_macro": round(f1_m, 4),
                "precision_weighted": round(prec_w, 4),
                "recall_weighted": round(rec_w, 4),
                "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
                "cv_score": round(float(cv_score), 4) if cv_score is not None else None,
            }

            labels_idx = list(range(len(class_names))) if class_names else sorted(np.unique(np.concatenate([y_test, y_pred])).tolist())
            cm = confusion_matrix(y_test, y_pred, labels=labels_idx)
            cm_labels = class_names if class_names else [str(i) for i in labels_idx]
            cm_payload = {"labels": cm_labels, "matrix": cm.tolist()}

            cr_dict = classification_report(
                y_test, y_pred, labels=labels_idx, target_names=cm_labels, output_dict=True, zero_division=0
            )
            report_rows = []
            for k, v in cr_dict.items():
                if isinstance(v, dict):
                    report_rows.append(
                        {
                            "label": str(k),
                            "precision": round(float(v.get("precision", 0)), 4),
                            "recall": round(float(v.get("recall", 0)), 4),
                            "f1_score": round(float(v.get("f1-score", 0)), 4),
                            "support": int(v.get("support", 0)),
                        }
                    )

            boundary_payload = (
                _compute_pca_decision_boundary(
                    pipeline, model_id, model_params, X_train, y_train, X_test, y_test, y_pred, class_names
                )
                if include_boundary and model_id != "VotingEnsemble"
                else None
            )

        # Predictions table preview
        target_labels_pred = (
            label_encoder.inverse_transform(y_pred) if (label_encoder is not None and not is_multi) else y_pred
        )
        target_labels_true = (
            label_encoder.inverse_transform(y_test) if (label_encoder is not None and not is_multi) else y_test
        )
        pred_preview = _build_prediction_preview(
            data_bundle["X_test"], target_labels_true, target_labels_pred, is_multi
        )

        return {
            "model_id": model_id,
            "model_name": model_name,
            "problem_type": "classification",
            "primary_score": metrics["accuracy"],
            "metrics": metrics,
            "confusion_matrix": cm_payload,
            "classification_report": report_rows,
            "roc_curve": roc_payload,
            "feature_importance": feature_importance,
            "pca_boundary": boundary_payload,
            "best_params": _stringify_params(best_params or model_params),
            "grid_results": grid_results or [],
            "train_time_sec": round(train_time_sec, 3),
            "predictions_preview": pred_preview,
        }

    # ---------------- REGRESSION ----------------
    r2 = float(r2_score(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(math.sqrt(mse))
    mae = float(mean_absolute_error(y_test, y_pred))

    n_samples = len(X_test)
    try:
        n_features = int(pipeline.named_steps["preprocessor"].transform(X_test.iloc[:1]).shape[1])
    except Exception:
        n_features = int(X_test.shape[1])
    adjusted_r2 = (
        float(1.0 - (1.0 - r2) * (n_samples - 1) / (n_samples - n_features - 1))
        if n_samples > n_features + 1
        else None
    )

    y_t_flat = np.asarray(y_test, dtype=float).ravel()
    y_p_flat = np.asarray(y_pred, dtype=float).ravel()
    nonzero = np.abs(y_t_flat) > 1e-8
    mape = float(np.mean(np.abs((y_t_flat[nonzero] - y_p_flat[nonzero]) / y_t_flat[nonzero])) * 100) if nonzero.any() else None

    metrics = {
        "r2": round(r2, 4),
        "adjusted_r2": round(adjusted_r2, 4) if adjusted_r2 is not None else None,
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "mape": round(mape, 2) if mape is not None else None,
        "cv_score": round(float(cv_score), 4) if cv_score is not None else None,
    }

    n_pts = min(len(y_t_flat), 250)
    idx = np.linspace(0, len(y_t_flat) - 1, n_pts, dtype=int)
    actual_vs_pred = [
        {
            "actual": round(float(y_t_flat[i]), 4),
            "predicted": round(float(y_p_flat[i]), 4),
            "residual": round(float(y_t_flat[i] - y_p_flat[i]), 4),
        }
        for i in idx
    ]
    residuals = y_t_flat - y_p_flat
    counts, edges = np.histogram(residuals, bins=12)
    residual_hist = [
        {"bin": f"{edges[i]:.2g}", "count": int(counts[i])}
        for i in range(len(counts))
    ]
    pred_preview = _build_prediction_preview(data_bundle["X_test"], y_test, y_pred, is_multi)

    return {
        "model_id": model_id,
        "model_name": model_name,
        "problem_type": "regression",
        "primary_score": metrics["r2"],
        "metrics": metrics,
        "actual_vs_predicted": actual_vs_pred,
        "residual_histogram": residual_hist,
        "feature_importance": feature_importance,
        "best_params": _stringify_params(best_params or model_params),
        "grid_results": grid_results or [],
        "train_time_sec": round(train_time_sec, 3),
        "predictions_preview": pred_preview,
    }


def _stringify_params(params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not params:
        return {}
    out = {}
    for k, v in params.items():
        clean_k = k.replace("model__estimator__", "").replace("model__", "")
        if isinstance(v, tuple):
            out[clean_k] = str(v)
        elif v is None:
            out[clean_k] = "None"
        else:
            out[clean_k] = _safe_json_val(v)
    return out


def _build_prediction_preview(
    X_test: pd.DataFrame,
    y_true: Any,
    y_pred: Any,
    is_multi: bool,
) -> List[Dict[str, Any]]:
    rows = []
    n = min(len(X_test), 50)
    feature_cols = list(X_test.columns[:5])
    for i in range(n):
        row = {str(c): _safe_json_val(X_test.iloc[i][c]) for c in feature_cols}
        if is_multi:
            row["actual"] = str(list(y_true[i]))
            row["predicted"] = str(list(y_pred[i]))
        else:
            row["actual"] = _safe_json_val(y_true[i])
            row["predicted"] = _safe_json_val(y_pred[i])
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Training Entry Points: Custom Model & AutoML Best-Model Search
# ---------------------------------------------------------------------------


def _safe_cv_splitter(problem_type: str, y_train: np.ndarray, requested_cv: int, is_multi: bool):
    n_samples = len(y_train)
    cv = max(2, min(requested_cv, n_samples // 2))
    if problem_type == "classification" and not is_multi:
        min_cls = int(np.min(np.bincount(y_train)))
        cv = max(2, min(cv, min_cls))
        if min_cls < 2:
            return None
        return StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    return KFold(n_splits=cv, shuffle=True, random_state=42)


def train_single_or_grid_model(
    model_id: str,
    tuning_mode: str,  # "single" | "grid"
    params: Dict[str, Any],
    param_grid: Dict[str, Any],
    problem_type: str,
    data_bundle: Dict[str, Any],
    preprocessing_cfg: Dict[str, Any],
    cv_folds: int = 5,
    scoring: Optional[str] = None,
    include_boundary: bool = True,
) -> Tuple[Dict[str, Any], Pipeline, Optional[pd.DataFrame]]:
    """Train a single model with custom params or a custom GridSearchCV grid."""
    t0 = time.perf_counter()
    preprocessor, num_cols, cat_cols = build_preprocessor(
        data_bundle["X_train"],
        list(data_bundle["X_train"].columns),
        column_types=preprocessing_cfg.get("column_types"),
        num_imputer=preprocessing_cfg.get("num_imputer", "median"),
        cat_imputer=preprocessing_cfg.get("cat_imputer", "most_frequent"),
        scaler_name=preprocessing_cfg.get("scaler", "standard"),
    )

    is_multi = data_bundle["is_multi_output"]
    base_est = _create_estimator(model_id, params if tuning_mode == "single" else {})
    if is_multi:
        est = MultiOutputClassifier(base_est) if problem_type == "classification" else MultiOutputRegressor(base_est)
    else:
        est = base_est

    pipe = Pipeline([("preprocessor", preprocessor), ("model", est)])

    X_train = data_bundle["X_train"]
    y_train = data_bundle["y_train"]
    cv_splitter = _safe_cv_splitter(problem_type, y_train, cv_folds, is_multi)
    default_scoring = "accuracy" if problem_type == "classification" else "r2"
    metric_name = scoring or default_scoring

    best_params = params
    cv_score = None
    grid_results: List[Dict[str, Any]] = []

    if tuning_mode == "grid" and param_grid and cv_splitter is not None:
        norm_grid = _normalize_param_grid(param_grid, is_multi)
        total_combos = 1
        for v in norm_grid.values():
            total_combos *= len(v)
        if total_combos > 36:
            search = RandomizedSearchCV(
                pipe,
                param_distributions=norm_grid,
                n_iter=min(24, total_combos),
                cv=cv_splitter,
                scoring=metric_name,
                n_jobs=1,
                random_state=42,
                error_score="raise",
            )
        else:
            search = GridSearchCV(
                pipe,
                param_grid=norm_grid,
                cv=cv_splitter,
                scoring=metric_name,
                n_jobs=1,
                error_score="raise",
            )
        search.fit(X_train, y_train)
        fitted_pipe = search.best_estimator_
        cv_score = float(search.best_score_)
        best_params = _stringify_params(search.best_params_)

        # Top 10 grid combinations
        cv_res = search.cv_results_
        order = np.argsort(cv_res["mean_test_score"])[::-1][:10]
        for idx in order:
            grid_results.append(
                {
                    "params": _stringify_params(cv_res["params"][idx]),
                    "mean_score": round(float(cv_res["mean_test_score"][idx]), 4),
                    "std_score": round(float(cv_res["std_test_score"][idx]), 4),
                }
            )
    else:
        if cv_splitter is not None:
            try:
                scores = cross_val_score(pipe, X_train, y_train, cv=cv_splitter, scoring=metric_name, n_jobs=1)
                cv_score = float(np.mean(scores))
            except Exception:
                cv_score = None
        pipe.fit(X_train, y_train)
        fitted_pipe = pipe

    elapsed = time.perf_counter() - t0
    meta = MODEL_CATALOG[model_id]
    eval_result = evaluate_fitted_pipeline(
        pipeline=fitted_pipe,
        model_id=model_id,
        model_name=meta["name"],
        model_params=best_params,
        problem_type=problem_type,
        data_bundle=data_bundle,
        num_cols=num_cols,
        cat_cols=cat_cols,
        cv_score=cv_score,
        train_time_sec=elapsed,
        best_params=best_params,
        grid_results=grid_results,
        include_boundary=include_boundary,
    )

    # Generate inference dataframe if unlabeled test dataset was uploaded, or test predictions CSV
    pred_df = _build_export_predictions_df(fitted_pipe, data_bundle)
    return eval_result, fitted_pipe, pred_df


def _build_export_predictions_df(pipeline: Pipeline, data_bundle: Dict[str, Any]) -> pd.DataFrame:
    """Create downloadable predictions DataFrame for either uploaded unlabeled test data or X_test."""
    le = data_bundle["label_encoder"]
    is_multi = data_bundle["is_multi_output"]

    if data_bundle["X_inference"] is not None:
        df_out = data_bundle["inference_raw_df"].copy()
        preds = pipeline.predict(data_bundle["X_inference"])
        if le is not None and not is_multi:
            preds = le.inverse_transform(preds)
        if is_multi:
            for j in range(preds.shape[1]):
                df_out[f"predicted_target_{j+1}"] = preds[:, j]
        else:
            df_out["predicted_target"] = preds
        return df_out

    df_out = data_bundle["test_raw_df"].copy()
    preds = pipeline.predict(data_bundle["X_test"])
    y_true = data_bundle["y_test"]
    if le is not None and not is_multi:
        preds = le.inverse_transform(preds)
        y_true = le.inverse_transform(y_true)
    if is_multi:
        for j in range(preds.shape[1]):
            df_out[f"actual_target_{j+1}"] = y_true[:, j]
            df_out[f"predicted_target_{j+1}"] = preds[:, j]
    else:
        df_out["actual_target"] = y_true
        df_out["predicted_target"] = preds
    return df_out


def _build_zoom_grid(
    model_id: str,
    current_params: Dict[str, Any],
    round_idx: int,
) -> Dict[str, List[Any]]:
    """
    Generate a zoomed-in neighborhood parameter grid around `current_params`
    for multi-round iterative AutoML refinement.
    """
    meta = MODEL_CATALOG[model_id]
    param_specs = {p["name"]: p for p in meta.get("params", [])}
    default_grid = meta.get("grid_default", {})
    zoom_grid: Dict[str, List[Any]] = {}

    # Tighter spread on later rounds
    spread = 0.35 if round_idx == 2 else 0.18

    for name, spec in param_specs.items():
        ptype = spec["type"]
        cur = current_params.get(name, spec.get("default"))

        if ptype == "int":
            lo, hi = int(spec["min"]), int(spec["max"])
            try:
                cur_int = int(cur) if cur is not None else int(spec["default"])
            except Exception:
                cur_int = int(spec["default"])
            delta = max(1, int(round(abs(cur_int) * spread)))
            if hi - lo <= 20:
                delta = 1 if round_idx >= 3 else 2
            cands = sorted(set([
                max(lo, min(hi, cur_int - delta)),
                max(lo, min(hi, cur_int)),
                max(lo, min(hi, cur_int + delta)),
            ]))
            zoom_grid[name] = cands

        elif ptype == "int_nullable":
            lo, hi = int(spec["min"]), int(spec["max"])
            if cur in (None, "None", "none", 0, ""):
                zoom_grid[name] = [None, 10, 20] if round_idx == 2 else [None, 12]
            else:
                try:
                    d = int(cur)
                except Exception:
                    d = 10
                step = 2 if round_idx == 2 else 1
                cands: List[Any] = sorted(set([
                    max(lo, min(hi, d - step)),
                    max(lo, min(hi, d)),
                    max(lo, min(hi, d + step)),
                ]))
                zoom_grid[name] = cands

        elif ptype == "float":
            lo, hi = float(spec["min"]), float(spec["max"])
            try:
                cur_f = float(cur) if cur is not None else float(spec["default"])
            except Exception:
                cur_f = float(spec["default"])
            if cur_f <= 0:
                cands = sorted(set([round(lo, 6), round(min(hi, lo + float(spec["step"])), 6)]))
            else:
                factors = [0.65, 1.0, 1.5] if round_idx == 2 else [0.85, 1.0, 1.2]
                cands = sorted(set([
                    round(max(lo, min(hi, cur_f * f)), 8)
                    for f in factors
                ]))
            zoom_grid[name] = cands

        elif ptype in ("select", "select_tuple"):
            if round_idx == 2:
                opts = list(default_grid.get(name, spec.get("options", [cur])))
                if cur not in opts and cur is not None:
                    opts = [cur] + opts
                zoom_grid[name] = opts[:2]
            else:
                zoom_grid[name] = [cur] if cur is not None else [spec["default"]]

        elif ptype == "bool":
            zoom_grid[name] = [bool(cur)] if round_idx >= 3 else [True, False]

    # Preserve fixed safety params (probability=True, verbose=-1, eval_metric=logloss)
    for k in ("probability", "verbose", "eval_metric"):
        if k in default_grid:
            zoom_grid[k] = default_grid[k]

    return zoom_grid


def iterative_autotune_model(
    model_id: str,
    problem_type: str,
    data_bundle: Dict[str, Any],
    preprocessing_cfg: Dict[str, Any],
    initial_params: Optional[Dict[str, Any]] = None,
    initial_test_score: Optional[float] = None,
    initial_cv_score: Optional[float] = None,
    cv_folds: int = 5,
    scoring: Optional[str] = None,
    max_rounds: int = 3,
    include_boundary: bool = False,
) -> Tuple[Dict[str, Any], Pipeline, pd.DataFrame]:
    """
    Iteratively tune a promising model across up to `max_rounds` refinement rounds:
      Round 1: Broad exploration grid
      Round 2: Zoomed neighborhood search around Round 1 optimum
      Round 3: Fine local polish (stops early if CV score converged)
    """
    t0 = time.perf_counter()
    preprocessor, num_cols, cat_cols = build_preprocessor(
        data_bundle["X_train"],
        list(data_bundle["X_train"].columns),
        column_types=preprocessing_cfg.get("column_types"),
        num_imputer=preprocessing_cfg.get("num_imputer", "median"),
        cat_imputer=preprocessing_cfg.get("cat_imputer", "most_frequent"),
        scaler_name=preprocessing_cfg.get("scaler", "standard"),
    )

    is_multi = data_bundle["is_multi_output"]
    base_est = _create_estimator(model_id, {})
    est = (
        (MultiOutputClassifier(base_est) if problem_type == "classification" else MultiOutputRegressor(base_est))
        if is_multi
        else base_est
    )
    pipe = Pipeline([("preprocessor", preprocessor), ("model", est)])

    X_train = data_bundle["X_train"]
    y_train = data_bundle["y_train"]
    cv_splitter = _safe_cv_splitter(problem_type, y_train, cv_folds, is_multi)
    default_scoring = "accuracy" if problem_type == "classification" else "r2"
    metric_name = scoring or default_scoring

    # Establish baseline CV score if not provided
    best_cv = initial_cv_score
    if best_cv is None and cv_splitter is not None:
        try:
            base_pipe = Pipeline([("preprocessor", preprocessor), ("model", _create_estimator(model_id, initial_params or {}))])
            if is_multi:
                base_pipe = Pipeline([
                    ("preprocessor", preprocessor),
                    ("model", MultiOutputClassifier(_create_estimator(model_id, initial_params or {})) if problem_type == "classification" else MultiOutputRegressor(_create_estimator(model_id, initial_params or {}))),
                ])
            best_cv = float(np.mean(cross_val_score(base_pipe, X_train, y_train, cv=cv_splitter, scoring=metric_name, n_jobs=1)))
        except Exception:
            best_cv = None

    current_best_params: Dict[str, Any] = dict(initial_params or {})
    best_overall_cv: float = best_cv if best_cv is not None else -1e9
    best_estimator: Optional[Pipeline] = None
    round_history: List[Dict[str, Any]] = []
    converged = False
    stage_labels = {1: "Broad Search", 2: "Neighborhood Zoom", 3: "Fine Polish"}

    for r_idx in range(1, max(1, min(max_rounds, 4)) + 1):
        if r_idx == 1:
            raw_grid = dict(MODEL_CATALOG[model_id]["grid_default"])
        else:
            raw_grid = _build_zoom_grid(model_id, current_best_params, r_idx)

        norm_grid = _normalize_param_grid(raw_grid, is_multi)
        total_combos = 1
        for vals in norm_grid.values():
            total_combos *= len(vals)

        if cv_splitter is not None:
            if total_combos > 16:
                search = RandomizedSearchCV(
                    pipe,
                    param_distributions=norm_grid,
                    n_iter=12,
                    cv=cv_splitter,
                    scoring=metric_name,
                    n_jobs=1,
                    random_state=42 + r_idx,
                    error_score="raise",
                )
            else:
                search = GridSearchCV(
                    pipe,
                    param_grid=norm_grid,
                    cv=cv_splitter,
                    scoring=metric_name,
                    n_jobs=1,
                    error_score="raise",
                )
            search.fit(X_train, y_train)
            round_cv = float(search.best_score_)
            round_params = _stringify_params(search.best_params_)
            round_est = search.best_estimator_
        else:
            pipe.fit(X_train, y_train)
            round_cv = 0.0
            round_params = current_best_params
            round_est = pipe

        round_history.append(
            {
                "round": r_idx,
                "stage": stage_labels.get(r_idx, f"Round {r_idx}"),
                "combinations_tested": int(min(total_combos, 12) if total_combos > 16 else total_combos),
                "cv_score": round(round_cv, 4),
                "best_params": round_params,
            }
        )

        improved = round_cv > best_overall_cv + 1e-5
        if improved or best_estimator is None:
            best_overall_cv = round_cv
            current_best_params = round_params
            best_estimator = round_est
        elif r_idx >= 2:
            # Score plateaued — stop early
            converged = True
            break

    if best_estimator is None:
        pipe.fit(X_train, y_train)
        best_estimator = pipe

    elapsed = time.perf_counter() - t0
    meta = MODEL_CATALOG[model_id]
    eval_result = evaluate_fitted_pipeline(
        pipeline=best_estimator,
        model_id=model_id,
        model_name=meta["name"],
        model_params=current_best_params,
        problem_type=problem_type,
        data_bundle=data_bundle,
        num_cols=num_cols,
        cat_cols=cat_cols,
        cv_score=best_overall_cv if best_overall_cv > -1e8 else None,
        train_time_sec=elapsed,
        best_params=current_best_params,
        grid_results=[],
        include_boundary=include_boundary,
    )

    final_test = eval_result["primary_score"]
    baseline_test = initial_test_score if initial_test_score is not None else final_test
    eval_result["tuning_report"] = {
        "initial_cv_score": round(float(best_cv), 4) if best_cv is not None else None,
        "final_cv_score": round(float(best_overall_cv), 4) if best_overall_cv > -1e8 else None,
        "initial_test_score": round(float(baseline_test), 4),
        "final_test_score": round(float(final_test), 4),
        "test_delta": round(float(final_test - baseline_test), 4),
        "rounds_run": len(round_history),
        "converged": converged or len(round_history) == max_rounds,
        "best_params": current_best_params,
        "round_history": round_history,
    }

    pred_df = _build_export_predictions_df(best_estimator, data_bundle)
    return eval_result, best_estimator, pred_df


def run_deep_autotune(
    candidate_models: List[Dict[str, Any]],
    problem_type: str,
    data_bundle: Dict[str, Any],
    preprocessing_cfg: Dict[str, Any],
    top_k: int = 3,
    min_good_score: Optional[float] = None,
    max_rounds: int = 3,
    cv_folds: int = 5,
    scoring: Optional[str] = None,
    include_ensemble: bool = True,
    progress_callback: Optional[Callable[[int, int, str, Optional[Dict[str, Any]]], None]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Pipeline], Dict[str, pd.DataFrame]]:
    """
    Filter promising models meeting `min_good_score`, iteratively auto-tune the Top `top_k`
    until convergence, rebuild the Voting Ensemble from tuned winners, and return full reports.
    """
    valid_candidates = [
        c for c in candidate_models
        if c.get("model_id") in MODEL_CATALOG and MODEL_CATALOG[c["model_id"]]["task"] == problem_type
    ]
    if not valid_candidates:
        raise ValueError("No eligible base models provided for auto-tuning.")

    threshold = (
        min_good_score
        if min_good_score is not None
        else (0.5 if problem_type == "classification" else 0.0)
    )
    qualified = [
        c for c in valid_candidates
        if (c.get("primary_score") is None or float(c["primary_score"]) >= threshold)
    ]
    threshold_met = len(qualified) > 0
    # If nothing met threshold, still auto-tune the single top candidate so user gets improvement report
    targets = (qualified if threshold_met else valid_candidates[:1])[:max(1, min(top_k, 5))]

    tuned_results: List[Dict[str, Any]] = []
    pipelines: Dict[str, Pipeline] = {}
    pred_dfs: Dict[str, pd.DataFrame] = {}
    errors: List[Dict[str, str]] = []
    total = len(targets) + (1 if include_ensemble and not data_bundle["is_multi_output"] and len(targets) >= 2 else 0)

    for idx, cand in enumerate(targets):
        mid = cand["model_id"]
        if progress_callback:
            progress_callback(idx, total, f"Auto-tuning {MODEL_CATALOG[mid]['name']} (up to {max_rounds} rounds)", None)
        try:
            res, pipe, pdf = iterative_autotune_model(
                model_id=mid,
                problem_type=problem_type,
                data_bundle=data_bundle,
                preprocessing_cfg=preprocessing_cfg,
                initial_params=cand.get("best_params"),
                initial_test_score=cand.get("primary_score"),
                initial_cv_score=cand.get("cv_score"),
                cv_folds=cv_folds,
                scoring=scoring,
                max_rounds=max_rounds,
                include_boundary=False,
            )
            tuned_results.append(res)
            pipelines[mid] = pipe
            pred_dfs[mid] = pdf
            if progress_callback:
                progress_callback(idx + 1, total, MODEL_CATALOG[mid]["name"], res)
        except Exception as exc:
            errors.append({"model_id": mid, "model_name": MODEL_CATALOG[mid]["name"], "error": str(exc)})

    if not tuned_results:
        raise RuntimeError(f"Auto-tuning failed for all target models. First error: {errors[0]['error'] if errors else 'Unknown'}")

    sort_key = scoring if scoring and scoring in tuned_results[0]["metrics"] else ("accuracy" if problem_type == "classification" else "r2")
    tuned_results.sort(
        key=lambda r: (r["metrics"].get(sort_key) if r["metrics"].get(sort_key) is not None else -1e9),
        reverse=True,
    )

    if include_ensemble and not data_bundle["is_multi_output"] and len(tuned_results) >= 2:
        if progress_callback:
            progress_callback(len(targets), total, "Building Tuned Voting Ensemble", None)
        try:
            t0 = time.perf_counter()
            top_members = tuned_results[:3]
            estimators = [(r["model_id"], clone(pipelines[r["model_id"]].named_steps["model"])) for r in top_members]
            preprocessor, num_cols, cat_cols = build_preprocessor(
                data_bundle["X_train"],
                list(data_bundle["X_train"].columns),
                column_types=preprocessing_cfg.get("column_types"),
                num_imputer=preprocessing_cfg.get("num_imputer", "median"),
                cat_imputer=preprocessing_cfg.get("cat_imputer", "most_frequent"),
                scaler_name=preprocessing_cfg.get("scaler", "standard"),
            )
            if problem_type == "classification":
                all_proba = all(hasattr(e[1], "predict_proba") for e in estimators)
                voting_est = VotingClassifier(estimators=estimators, voting="soft" if all_proba else "hard")
            else:
                voting_est = VotingRegressor(estimators=estimators)
            ens_pipe = Pipeline([("preprocessor", preprocessor), ("model", voting_est)])
            ens_pipe.fit(data_bundle["X_train"], data_bundle["y_train"])
            elapsed = time.perf_counter() - t0
            ens_res = evaluate_fitted_pipeline(
                pipeline=ens_pipe,
                model_id="VotingEnsemble",
                model_name=f"Tuned Ensemble ({', '.join(r['model_id'] for r in top_members)})",
                model_params={"members": [r["model_id"] for r in top_members]},
                problem_type=problem_type,
                data_bundle=data_bundle,
                num_cols=num_cols,
                cat_cols=cat_cols,
                cv_score=None,
                train_time_sec=elapsed,
                include_boundary=False,
            )
            tuned_results.append(ens_res)
            pipelines["VotingEnsemble"] = ens_pipe
            pred_dfs["VotingEnsemble"] = _build_export_predictions_df(ens_pipe, data_bundle)
            tuned_results.sort(
                key=lambda r: (r["metrics"].get(sort_key) if r["metrics"].get(sort_key) is not None else -1e9),
                reverse=True,
            )
        except Exception as exc:
            errors.append({"model_id": "VotingEnsemble", "model_name": "Tuned Ensemble", "error": str(exc)})

    best = tuned_results[0]
    if problem_type == "classification" and best["model_id"] != "VotingEnsemble" and not data_bundle["is_multi_output"]:
        best_pipe = pipelines[best["model_id"]]
        best["pca_boundary"] = _compute_pca_decision_boundary(
            best_pipe,
            best["model_id"],
            {},
            data_bundle["X_train"],
            data_bundle["y_train"],
            data_bundle["X_test"],
            data_bundle["y_test"],
            best_pipe.predict(data_bundle["X_test"]),
            data_bundle["class_names"],
        )

    for rank, r in enumerate(tuned_results, start=1):
        r["rank"] = rank

    summary = {
        "mode": "deep_autotune",
        "problem_type": problem_type,
        "eval_source": data_bundle["eval_source"],
        "has_uploaded_test": data_bundle["has_uploaded_test"],
        "has_test_targets": data_bundle["has_test_targets"],
        "threshold_used": threshold,
        "threshold_met": threshold_met,
        "best_model_id": best["model_id"],
        "best_model_name": best["model_name"],
        "best_params": best.get("best_params", {}),
        "leaderboard": tuned_results,
        "errors": errors,
    }
    return summary, pipelines, pred_dfs


def run_automl_benchmark(
    model_ids: List[str],
    search_mode: str,  # "fast" | "tuned"
    problem_type: str,
    data_bundle: Dict[str, Any],
    preprocessing_cfg: Dict[str, Any],
    cv_folds: int = 5,
    scoring: Optional[str] = None,
    include_ensemble: bool = True,
    auto_refine_top: bool = False,
    refine_top_k: int = 3,
    min_good_score: Optional[float] = None,
    max_tune_rounds: int = 3,
    progress_callback: Optional[Callable[[int, int, str, Optional[Dict[str, Any]]], None]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Pipeline], Dict[str, pd.DataFrame]]:
    """
    Benchmark all selected models, rank them, optionally auto-tune top promising models
    iteratively until optimal parameters, optionally build a Top-3 Voting Ensemble,
    and return the complete leaderboard + best model details + fitted pipelines.
    """
    available = [m for m in model_ids if m in MODEL_CATALOG and MODEL_CATALOG[m]["task"] == problem_type]
    if not available:
        available = [k for k, v in MODEL_CATALOG.items() if v["task"] == problem_type]

    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []
    pipelines: Dict[str, Pipeline] = {}
    pred_dfs: Dict[str, pd.DataFrame] = {}

    refine_steps = refine_top_k if auto_refine_top else 0
    total = len(available) + refine_steps + (1 if include_ensemble and not data_bundle["is_multi_output"] else 0)

    for idx, model_id in enumerate(available):
        if progress_callback:
            progress_callback(idx, total, MODEL_CATALOG[model_id]["name"], None)
        try:
            grid = MODEL_CATALOG[model_id]["fast_grid"] if search_mode == "fast" else MODEL_CATALOG[model_id]["grid_default"]
            tuning = "grid" if search_mode == "tuned" else ("grid" if search_mode == "fast" and len(grid) > 0 else "single")
            # For fast mode, keep grid tiny or single pass for heavy models on large data
            if search_mode == "fast" and len(data_bundle["X_train"]) > 3000:
                tuning = "single"
                grid = {}

            res, pipe, pdf = train_single_or_grid_model(
                model_id=model_id,
                tuning_mode=tuning,
                params={},
                param_grid=grid,
                problem_type=problem_type,
                data_bundle=data_bundle,
                preprocessing_cfg=preprocessing_cfg,
                cv_folds=cv_folds,
                scoring=scoring,
                include_boundary=False,  # Compute boundary only for top/selected models to stay fast
            )
            results.append(res)
            pipelines[model_id] = pipe
            pred_dfs[model_id] = pdf
            if progress_callback:
                progress_callback(idx + 1, total, MODEL_CATALOG[model_id]["name"], res)
        except Exception as exc:
            errors.append({"model_id": model_id, "model_name": MODEL_CATALOG[model_id]["name"], "error": str(exc)})

    if not results:
        raise RuntimeError(f"All models failed to train. First error: {errors[0]['error'] if errors else 'Unknown'}")

    # Sort leaderboard
    sort_key = scoring if scoring and scoring in results[0]["metrics"] else ("accuracy" if problem_type == "classification" else "r2")
    results.sort(key=lambda r: (r["metrics"].get(sort_key) if r["metrics"].get(sort_key) is not None else -1e9), reverse=True)

    # Stage 2: Optional iterative auto-tuning of top promising models if results meet threshold
    auto_refined_ids: List[str] = []
    if auto_refine_top:
        threshold = min_good_score if min_good_score is not None else (0.5 if problem_type == "classification" else 0.0)
        qualifying = [
            r for r in results
            if r["primary_score"] is not None and float(r["primary_score"]) >= threshold
        ][:max(1, min(refine_top_k, 5))]
        if not qualifying:
            qualifying = results[:1]

        for r_i, cand in enumerate(qualifying):
            mid = cand["model_id"]
            if progress_callback:
                progress_callback(len(available) + r_i, total, f"Stage 2 Auto-Tuning: {cand['model_name']}", None)
            try:
                tuned_res, tuned_pipe, tuned_pdf = iterative_autotune_model(
                    model_id=mid,
                    problem_type=problem_type,
                    data_bundle=data_bundle,
                    preprocessing_cfg=preprocessing_cfg,
                    initial_params=cand.get("best_params"),
                    initial_test_score=cand.get("primary_score"),
                    initial_cv_score=cand["metrics"].get("cv_score"),
                    cv_folds=cv_folds,
                    scoring=scoring,
                    max_rounds=max_tune_rounds,
                    include_boundary=False,
                )
                # Replace entry if tuned improved or matches
                for j, existing in enumerate(results):
                    if existing["model_id"] == mid:
                        results[j] = tuned_res
                        break
                pipelines[mid] = tuned_pipe
                pred_dfs[mid] = tuned_pdf
                auto_refined_ids.append(mid)
            except Exception as exc:
                errors.append({"model_id": mid, "model_name": f"{cand['model_name']} (Auto-Tune)", "error": str(exc)})

        results.sort(key=lambda r: (r["metrics"].get(sort_key) if r["metrics"].get(sort_key) is not None else -1e9), reverse=True)

    # Optional Voting Ensemble from Top 3 models (same preprocessor)
    if include_ensemble and not data_bundle["is_multi_output"] and len(results) >= 2:
        if progress_callback:
            progress_callback(len(available) + refine_steps, total, "Top-3 Voting Ensemble", None)
        try:
            t0 = time.perf_counter()
            top_models = results[:3]
            estimators = []
            for r in top_models:
                mid = r["model_id"]
                est = clone(pipelines[mid].named_steps["model"])
                estimators.append((mid, est))

            preprocessor, num_cols, cat_cols = build_preprocessor(
                data_bundle["X_train"],
                list(data_bundle["X_train"].columns),
                column_types=preprocessing_cfg.get("column_types"),
                num_imputer=preprocessing_cfg.get("num_imputer", "median"),
                cat_imputer=preprocessing_cfg.get("cat_imputer", "most_frequent"),
                scaler_name=preprocessing_cfg.get("scaler", "standard"),
            )
            if problem_type == "classification":
                all_proba = all(hasattr(e[1], "predict_proba") for e in estimators)
                voting_est = VotingClassifier(estimators=estimators, voting="soft" if all_proba else "hard")
            else:
                voting_est = VotingRegressor(estimators=estimators)

            ens_pipe = Pipeline([("preprocessor", preprocessor), ("model", voting_est)])
            ens_pipe.fit(data_bundle["X_train"], data_bundle["y_train"])
            elapsed = time.perf_counter() - t0
            ens_res = evaluate_fitted_pipeline(
                pipeline=ens_pipe,
                model_id="VotingEnsemble",
                model_name=f"Voting Ensemble ({', '.join(r['model_id'] for r in top_models)})",
                model_params={"members": [r["model_id"] for r in top_models]},
                problem_type=problem_type,
                data_bundle=data_bundle,
                num_cols=num_cols,
                cat_cols=cat_cols,
                cv_score=None,
                train_time_sec=elapsed,
                include_boundary=False,
            )
            results.append(ens_res)
            pipelines["VotingEnsemble"] = ens_pipe
            pred_dfs["VotingEnsemble"] = _build_export_predictions_df(ens_pipe, data_bundle)
            results.sort(
                key=lambda r: (r["metrics"].get(sort_key) if r["metrics"].get(sort_key) is not None else -1e9),
                reverse=True,
            )
        except Exception as exc:
            errors.append({"model_id": "VotingEnsemble", "model_name": "Voting Ensemble", "error": str(exc)})

    # Compute 2D PCA decision boundary for the #1 best model if classification
    best = results[0]
    if problem_type == "classification" and best["model_id"] != "VotingEnsemble" and not data_bundle["is_multi_output"]:
        best_pipe = pipelines[best["model_id"]]
        best["pca_boundary"] = _compute_pca_decision_boundary(
            best_pipe,
            best["model_id"],
            {},
            data_bundle["X_train"],
            data_bundle["y_train"],
            data_bundle["X_test"],
            data_bundle["y_test"],
            best_pipe.predict(data_bundle["X_test"]),
            data_bundle["class_names"],
        )

    for rank, r in enumerate(results, start=1):
        r["rank"] = rank

    summary = {
        "problem_type": problem_type,
        "eval_source": data_bundle["eval_source"],
        "has_uploaded_test": data_bundle["has_uploaded_test"],
        "has_test_targets": data_bundle["has_test_targets"],
        "best_model_id": best["model_id"],
        "best_model_name": best["model_name"],
        "best_params": best.get("best_params", {}),
        "auto_refined_ids": auto_refined_ids,
        "leaderboard": results,
        "errors": errors,
    }
    return summary, pipelines, pred_dfs
