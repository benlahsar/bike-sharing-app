"""Entraînement et export des pipelines scikit-learn pour la prévision horaire de vélos."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "hour.csv"
MODELS_DIR = BASE_DIR / "models"

TARGET = "cnt"
EXCLUDED_COLUMNS = ["cnt", "casual", "registered", "instant", "dteday"]
CATEGORICAL_FEATURES = [
    "season",
    "yr",
    "mnth",
    "hr",
    "holiday",
    "weekday",
    "workingday",
    "weathersit",
]
NUMERIC_FEATURES = ["temp", "atemp", "hum", "windspeed"]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES
ALPHA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]

MODEL_FILES = {
    "LinearRegression": "linear_regression.joblib",
    "Ridge": "ridge.joblib",
    "Lasso": "lasso.joblib",
    "DummyRegressor": "dummy_baseline.joblib",
}


def load_and_split_data(
    data_path: Path = DATA_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Charge hour.csv et effectue un découpage chronologique strict 60/20/20."""
    df = pd.read_csv(data_path).sort_values("instant").reset_index(drop=True)
    n = len(df)
    train_end = int(n * 0.60)
    validation_end = int(n * 0.80)

    train_df = df.iloc[:train_end].copy()
    validation_df = df.iloc[train_end:validation_end].copy()
    test_df = df.iloc[validation_end:].copy()
    return train_df, validation_df, test_df


def build_preprocessor() -> ColumnTransformer:
    """Construit le ColumnTransformer conforme au notebook d'origine."""
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ]
    )


def evaluate_predictions(y_true: pd.Series, y_pred: Any) -> dict[str, float]:
    """Calcule MAE, MSE, RMSE et R²."""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def train_and_export(
    data_path: Path = DATA_PATH,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Entraîne les modèles strictement sur Train, évalue sur Validation/Test et exporte via joblib."""
    train_df, validation_df, test_df = load_and_split_data(data_path)

    assert set(EXCLUDED_COLUMNS).isdisjoint(FEATURE_COLUMNS)
    assert set(CATEGORICAL_FEATURES + NUMERIC_FEATURES) == set(FEATURE_COLUMNS)

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET]
    X_validation, y_validation = validation_df[FEATURE_COLUMNS], validation_df[TARGET]
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET]

    preprocessor = build_preprocessor()
    tscv = TimeSeriesSplit(n_splits=5)

    linear_pipeline = Pipeline(
        steps=[
            ("preprocessing", clone(preprocessor)),
            ("regression", LinearRegression()),
        ]
    )
    linear_pipeline.fit(X_train, y_train)

    ridge_search = GridSearchCV(
        estimator=Pipeline(
            steps=[
                ("preprocessing", clone(preprocessor)),
                ("regression", Ridge()),
            ]
        ),
        param_grid={"regression__alpha": ALPHA_GRID},
        scoring="neg_mean_absolute_error",
        cv=tscv,
        n_jobs=1,
    )
    ridge_search.fit(X_train, y_train)

    lasso_search = GridSearchCV(
        estimator=Pipeline(
            steps=[
                ("preprocessing", clone(preprocessor)),
                ("regression", Lasso(max_iter=20_000)),
            ]
        ),
        param_grid={"regression__alpha": ALPHA_GRID},
        scoring="neg_mean_absolute_error",
        cv=tscv,
        n_jobs=1,
    )
    lasso_search.fit(X_train, y_train)

    dummy_baseline = DummyRegressor(strategy="mean")
    dummy_baseline.fit(X_train, y_train)

    fitted_models = {
        "LinearRegression": linear_pipeline,
        "Ridge": ridge_search.best_estimator_,
        "Lasso": lasso_search.best_estimator_,
        "DummyRegressor": dummy_baseline,
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    for model_name, model in fitted_models.items():
        joblib.dump(model, models_dir / MODEL_FILES[model_name], compress=3)

    validation_metrics = {
        name: evaluate_predictions(y_validation, model.predict(X_validation))
        for name, model in fitted_models.items()
    }
    test_metrics = {
        name: evaluate_predictions(y_test, model.predict(X_test))
        for name, model in fitted_models.items()
    }

    feature_names = linear_pipeline.named_steps[
        "preprocessing"
    ].get_feature_names_out()
    coefficients = linear_pipeline.named_steps["regression"].coef_
    coef_records = sorted(
        (
            {
                "feature": str(name),
                "coefficient": float(coef),
                "abs_coefficient": float(abs(coef)),
            }
            for name, coef in zip(feature_names, coefficients)
        ),
        key=lambda item: item["abs_coefficient"],
        reverse=True,
    )

    metadata: dict[str, Any] = {
        "dataset": {
            "total_rows": int(len(train_df) + len(validation_df) + len(test_df)),
            "target": TARGET,
            "excluded_columns": EXCLUDED_COLUMNS,
            "categorical_features": CATEGORICAL_FEATURES,
            "numeric_features": NUMERIC_FEATURES,
            "train_mean_cnt": float(y_train.mean()),
            "temp_atemp_corr_train": float(X_train["temp"].corr(X_train["atemp"])),
        },
        "splits": [
            {
                "split": "Train (60 %)",
                "rows": int(len(train_df)),
                "ratio": "60 %",
                "start_date": str(train_df["dteday"].iloc[0]),
                "end_date": str(train_df["dteday"].iloc[-1]),
                "mean_cnt": float(y_train.mean()),
            },
            {
                "split": "Validation (20 %)",
                "rows": int(len(validation_df)),
                "ratio": "20 %",
                "start_date": str(validation_df["dteday"].iloc[0]),
                "end_date": str(validation_df["dteday"].iloc[-1]),
                "mean_cnt": float(y_validation.mean()),
            },
            {
                "split": "Test (20 %)",
                "rows": int(len(test_df)),
                "ratio": "20 %",
                "start_date": str(test_df["dteday"].iloc[0]),
                "end_date": str(test_df["dteday"].iloc[-1]),
                "mean_cnt": float(y_test.mean()),
            },
        ],
        "hyperparameters": {
            "alpha_grid": ALPHA_GRID,
            "cv": "TimeSeriesSplit(n_splits=5)",
            "scoring": "neg_mean_absolute_error",
            "ridge_best_alpha": float(
                ridge_search.best_params_["regression__alpha"]
            ),
            "ridge_cv_mae": float(-ridge_search.best_score_),
            "lasso_best_alpha": float(
                lasso_search.best_params_["regression__alpha"]
            ),
            "lasso_cv_mae": float(-lasso_search.best_score_),
            "lasso_max_iter": 20_000,
        },
        "metrics": {
            "validation": validation_metrics,
            "test": test_metrics,
        },
        "top_coefficients": coef_records[:12],
        "linear_intercept": float(
            linear_pipeline.named_steps["regression"].intercept_
        ),
    }

    (models_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metadata


if __name__ == "__main__":
    summary = train_and_export()
    print("Entraînement et export terminés dans :", MODELS_DIR)
    print(
        f"Ridge meilleur alpha = {summary['hyperparameters']['ridge_best_alpha']} "
        f"(MAE CV = {summary['hyperparameters']['ridge_cv_mae']:.2f})"
    )
    print(
        f"Lasso meilleur alpha = {summary['hyperparameters']['lasso_best_alpha']} "
        f"(MAE CV = {summary['hyperparameters']['lasso_cv_mae']:.2f})"
    )
    for split_key in ("validation", "test"):
        print(f"\n--- Métriques {split_key.capitalize()} ---")
        for model_name, m in summary["metrics"][split_key].items():
            print(
                f"{model_name:16s} | MAE={m['MAE']:.2f} | MSE={m['MSE']:.2f} "
                f"| RMSE={m['RMSE']:.2f} | R²={m['R2']:.3f}"
            )
