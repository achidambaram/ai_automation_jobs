from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    FEATURES_FILE,
    METRICS_FILE,
    MODEL_DIR,
    MODEL_FILE,
    PREDICTIONS_FILE,
    SCALER_FILE,
    TRAIN_FRAME_FILE,
    TRAINING_FILE,
)
from .utils import ensure_dirs, save_json


NON_FEATURE_COLUMNS = {
    "soc_code", "aioe_title", "aioe_target", "occupation_title", "description"
}


@dataclass
class TrainingArtifacts:
    model_name: str
    feature_columns: List[str]
    metrics: Dict[str, Dict[str, float]]


def _build_models() -> Dict[str, Pipeline]:
    return {
        "ridge": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0, random_state=42)),
        ]),
        "elastic_net": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=10000, random_state=42)),
        ]),
        "gradient_boosting": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", GradientBoostingRegressor(random_state=42)),
        ]),
    }


def load_training_frame() -> pd.DataFrame:
    return pd.read_csv(TRAINING_FILE)


def get_feature_columns(frame: pd.DataFrame) -> List[str]:
    return [c for c in frame.columns if c not in NON_FEATURE_COLUMNS]


def train_models(requested_model: str = "auto") -> TrainingArtifacts:
    ensure_dirs([MODEL_DIR])
    frame = load_training_frame().copy()
    frame["weighted_exposure_index"] = frame["weighted_exposure_index"].fillna(0.0)

    feature_columns = get_feature_columns(frame)
    X = frame[feature_columns]
    y = frame["aioe_target"]

    models = _build_models()
    selected = models if requested_model == "auto" else {requested_model: models[requested_model]}
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    metrics = {}
    best_name, best_rmse, best_model = None, float("inf"), None
    best_pred = None

    for name, model in selected.items():
        scoring = {
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2",
        }
        cv = cross_validate(model, X, y, cv=kf, scoring=scoring, n_jobs=None)
        pred = cross_val_predict(model, X, y, cv=kf)
        rmse = -cv["test_rmse"].mean()
        mae = -cv["test_mae"].mean()
        r2 = cv["test_r2"].mean()
        metrics[name] = {"cv_rmse": float(rmse), "cv_mae": float(mae), "cv_r2": float(r2)}
        if rmse < best_rmse:
            best_name, best_rmse, best_model, best_pred = name, rmse, model, pred

    best_model.fit(X, y)
    joblib.dump(best_model, MODEL_FILE)
    save_json({"feature_columns": feature_columns, "best_model": best_name}, FEATURES_FILE)
    save_json(metrics, METRICS_FILE)

    prediction_frame = frame[["soc_code", "occupation_title", "aioe_target"]].copy()
    prediction_frame["predicted_exposure"] = best_pred
    prediction_frame["prediction_error"] = prediction_frame["aioe_target"] - prediction_frame["predicted_exposure"]
    prediction_frame.to_csv(PREDICTIONS_FILE, index=False)
    frame.to_csv(TRAIN_FRAME_FILE, index=False)

    return TrainingArtifacts(model_name=best_name, feature_columns=feature_columns, metrics=metrics)


def _linear_contributions(model: Pipeline, feature_names: List[str], X_row: pd.DataFrame) -> pd.DataFrame:
    transformed = model[:-1].transform(X_row)
    estimator = model.named_steps["model"]
    coeffs = estimator.coef_
    contrib = transformed[0] * coeffs
    out = pd.DataFrame({"feature": feature_names, "contribution": contrib})
    out["abs_contribution"] = out["contribution"].abs()
    return out.sort_values("abs_contribution", ascending=False)


def _tree_proxy_contributions(model: Pipeline, feature_names: List[str], X_row: pd.DataFrame, baseline: pd.Series) -> pd.DataFrame:
    x0 = baseline.copy()
    base_pred = float(model.predict(pd.DataFrame([x0]))[0])
    rows = []
    for feature in feature_names:
        x_tmp = x0.copy()
        x_tmp[feature] = X_row.iloc[0][feature]
        pred = float(model.predict(pd.DataFrame([x_tmp]))[0])
        rows.append({"feature": feature, "contribution": pred - base_pred})
    out = pd.DataFrame(rows)
    out["abs_contribution"] = out["contribution"].abs()
    return out.sort_values("abs_contribution", ascending=False)


def load_runtime_objects():
    model = joblib.load(MODEL_FILE)
    feature_payload = __import__("json").loads(FEATURES_FILE.read_text())
    feature_columns = feature_payload["feature_columns"]
    frame = pd.read_csv(TRAIN_FRAME_FILE)
    return model, feature_columns, frame


def predict_one(soc_code: str, top_k: int = 8) -> dict:
    model, feature_columns, frame = load_runtime_objects()
    row = frame.loc[frame["soc_code"] == soc_code]
    if row.empty:
        raise KeyError(f"SOC code not found: {soc_code}")

    X_row = row[feature_columns]
    prediction = float(model.predict(X_row)[0])
    actual = float(row.iloc[0]["aioe_target"])
    baseline = frame[feature_columns].median(numeric_only=True)

    if "scaler" in model.named_steps:
        contributions = _linear_contributions(model, feature_columns, X_row)
    else:
        contributions = _tree_proxy_contributions(model, feature_columns, X_row, baseline)

    top = contributions.head(top_k)
    return {
        "soc_code": soc_code,
        "occupation_title": row.iloc[0]["occupation_title"],
        "predicted_exposure": round(prediction, 4),
        "actual_exposure": round(actual, 4),
        "weighted_exposure_index": round(float(row.iloc[0].get("weighted_exposure_index", 0.0)), 4),
        "top_contributors": top[["feature", "contribution"]].round(4).to_dict(orient="records"),
    }
