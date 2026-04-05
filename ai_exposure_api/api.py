from __future__ import annotations

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import (
    BASE_DIR,
    OCCUPATION_LOOKUP_FILE,
    METRICS_FILE,
    MODEL_FILE,
    PREDICTIONS_FILE,
    TRAIN_FRAME_FILE,
)
from .modeling import predict_one
from .utils import fuzzy_rank, load_json


app = FastAPI(title="AI Occupational Exposure Risk API", version="1.0.0")

# Serve static frontend assets
STATIC_DIR = BASE_DIR / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class PredictRequest(BaseModel):
    query: str = Field(..., description="Occupation title or SOC code")
    top_k: int = Field(default=8, ge=3, le=20)


def _load_lookup() -> pd.DataFrame:
    try:
        return pd.read_csv(OCCUPATION_LOOKUP_FILE)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail="Model assets not found. Run fetch-data and train-model first.") from exc


def _resolve_query(query: str) -> dict:
    lookup = _load_lookup()
    q = query.strip()
    exact_soc = lookup.loc[lookup["soc_code"].astype(str).str.lower() == q.lower()]
    if not exact_soc.empty:
        row = exact_soc.iloc[0]
        return {"soc_code": row["soc_code"], "occupation_title": row["occupation_title"], "score": 1.0}

    titles = lookup["occupation_title"].fillna("").astype(str).tolist()
    ranked = fuzzy_rank(q, titles, limit=1)
    if not ranked:
        raise HTTPException(status_code=404, detail="No matching occupation found.")
    best_title, score = ranked[0]
    row = lookup.loc[lookup["occupation_title"] == best_title].iloc[0]
    return {"soc_code": row["soc_code"], "occupation_title": row["occupation_title"], "score": score}


@app.get("/", include_in_schema=False)
def root():
    """Serve the frontend."""
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "API is running. Visit /docs for Swagger UI."}


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_ready": MODEL_FILE.exists() and TRAIN_FRAME_FILE.exists(),
        "metrics_ready": METRICS_FILE.exists(),
    }


@app.get("/metrics")
def metrics() -> dict:
    try:
        return load_json(METRICS_FILE)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail="Metrics not found. Train the model first.") from exc


@app.get("/occupations")
def occupations(query: str = "", limit: int = 10) -> dict:
    lookup = _load_lookup()
    if not query.strip():
        sample = lookup[["soc_code", "occupation_title"]].head(limit).to_dict(orient="records")
        return {"results": sample}

    titles = lookup["occupation_title"].fillna("").astype(str).tolist()
    ranked = fuzzy_rank(query, titles, limit=limit)
    rows = []
    for title, score in ranked:
        row = lookup.loc[lookup["occupation_title"] == title].iloc[0]
        rows.append({"soc_code": row["soc_code"], "occupation_title": title, "match_score": score})
    return {"results": rows}


@app.get("/rankings")
def rankings() -> dict:
    """Return all occupations with their AI exposure scores, sorted by descending exposure."""
    try:
        df = pd.read_csv(PREDICTIONS_FILE)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail="Predictions not found. Train the model first.") from exc

    df = df.sort_values("aioe_target", ascending=False)
    records = df[["soc_code", "occupation_title", "aioe_target", "predicted_exposure"]].to_dict(orient="records")
    return {"rankings": records, "total": len(records)}


@app.post("/predict")
def predict(request: PredictRequest) -> dict:
    resolved = _resolve_query(request.query)
    try:
        result = predict_one(resolved["soc_code"], top_k=request.top_k)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    result["matched_query"] = resolved
    return result
