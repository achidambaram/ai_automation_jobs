# AI Occupational Exposure Risk API

A runnable Python project that fetches O*NET and AIOE data, trains an interpretable AI-occupational-exposure model, and serves predictions through a FastAPI API and terminal CLI.

## What this project does

- Downloads the latest O*NET Abilities and Occupation Data files
- Downloads the AIOE appendix workbook
- Builds occupation-level features from O*NET ability importance/level data
- Trains three candidate models:
  - Ridge Regression
  - Elastic Net
  - Gradient Boosting Regressor
- Selects the best model by cross-validated RMSE
- Exposes prediction and explanation endpoints
- Supports fuzzy search by job title or SOC code

## Data sources

- O*NET 30.2 current data files (Abilities, Occupation Data)
- Felten, Raj, and Seamans AIOE dataset (`AIOE_DataAppendix.xlsx`)

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m ai_exposure_api.cli fetch-data
python -m ai_exposure_api.cli train-model --model auto
python -m ai_exposure_api.cli predict --query "Data Scientist"
python -m ai_exposure_api.cli serve --host 127.0.0.1 --port 8000
```

Then open:

- `http://127.0.0.1:8000/docs` for Swagger UI
- `http://127.0.0.1:8000/health`

## Example API calls

```bash
curl "http://127.0.0.1:8000/occupations?query=data"
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{"query": "Data Scientist", "top_k": 8}'
```

## Project structure

```text
ai_exposure_repo/
├── ai_exposure_api/
│   ├── api.py
│   ├── cli.py
│   ├── config.py
│   ├── data_pipeline.py
│   ├── modeling.py
│   └── utils.py
├── data/
├── models/
├── tests/
├── README.md
└── requirements.txt
```

## Notes

- AIOE occupation rows and the latest O*NET release do not match perfectly because they come from different release vintages. The pipeline keeps the intersection of occupations that can be matched reliably by SOC code.
- For linear models, explanations are coefficient-based. For gradient boosting, explanations use permutation-style local contribution approximations around the selected occupation vector.
- The target is standardized exposure, so predictions should be interpreted relatively rather than as probabilities.
