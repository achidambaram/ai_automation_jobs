from __future__ import annotations

import argparse
import json

import uvicorn

from .api import _resolve_query
from .data_pipeline import build_training_dataset, fetch_raw_data
from .modeling import predict_one, train_models


def main() -> None:
    parser = argparse.ArgumentParser(description="AI Occupational Exposure Risk CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("fetch-data", help="Download raw O*NET and AIOE data and build the training dataset")

    train_parser = subparsers.add_parser("train-model", help="Train models and persist the best one")
    train_parser.add_argument("--model", default="auto", choices=["auto", "ridge", "elastic_net", "gradient_boosting"])

    predict_parser = subparsers.add_parser("predict", help="Predict exposure for a job title or SOC code")
    predict_parser.add_argument("--query", required=True)
    predict_parser.add_argument("--top-k", type=int, default=8)

    serve_parser = subparsers.add_parser("serve", help="Run the FastAPI server")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", default=8000, type=int)

    args = parser.parse_args()

    if args.command == "fetch-data":
        fetch_raw_data()
        frame = build_training_dataset()
        print(f"Built training dataset with {len(frame)} occupations and {frame.shape[1]} columns.")
        return

    if args.command == "train-model":
        artifacts = train_models(args.model)
        print(json.dumps({"best_model": artifacts.model_name, "metrics": artifacts.metrics}, indent=2))
        return

    if args.command == "predict":
        resolved = _resolve_query(args.query)
        result = predict_one(resolved["soc_code"], top_k=args.top_k)
        print(json.dumps(result, indent=2))
        return

    if args.command == "serve":
        uvicorn.run("ai_exposure_api.api:app", host=args.host, port=args.port, reload=False)
        return


if __name__ == "__main__":
    main()
