# E-Commerce Product Recommendation Engine

A runnable portfolio demo using synthetic click/cart/purchase events. Includes data ingestion, feature aggregation, item co-occurrence and TF-IDF candidates, a trained ML ranker, FastAPI serving, Streamlit UI, and Recall@K/NDCG@K evaluation.

> Demo data is synthetic—not real customer information. The project uses scikit-learn TF-IDF instead of FAISS/LightGBM to keep Windows setup fast and reliable while preserving the modular pipeline.

## Quick start (Windows PowerShell)

1. Extract the ZIP.
2. Open the extracted folder in VS Code: `D:\DATASCIENCE\E-Commerce-Product-Recommendation-Engine`
3. Open VS Code Terminal (PowerShell). Run each command separately:

```powershell
py -3.13 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python src\generate_data.py
python src\pipeline.py
```

If Python 3.13 is unavailable, use `py -3.14 -m venv .venv` instead.

## Start the API
In terminal 1, with `.venv` active:
```powershell
uvicorn src.api:app --reload --port 8000
```
Open http://127.0.0.1:8000/docs. Example:
`http://127.0.0.1:8000/recommend?user_id=U001&recent_item=I001&k=12`

## Start the UI
Open terminal 2 in VS Code, activate environment:
```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app\streamlit_app.py
```
Streamlit opens a browser tab. Enter user id (e.g. U001), optional seed item (I001), and click Recommend.

## Evaluate
```powershell
python src\evaluate.py
```

## Tests
```powershell
python -m pytest -q
```

## Project structure
- `data/raw/`: generated events and item catalog CSVs
- `data/processed/`: time splits and feature tables
- `models/`: trained ranker and TF-IDF vectorizer
- `src/generate_data.py`: creates deterministic synthetic data
- `src/pipeline.py`: validation, split, feature store, candidate/ranking training
- `src/recommender.py`: candidates, rank scoring, diversity, exploration
- `src/api.py`: FastAPI `/recommend`
- `app/streamlit_app.py`: demo dashboard
- `src/evaluate.py`: Recall@K and NDCG@K
- `tests/`: sanity tests

## Screenshots for portfolio
1. Streamlit recommendation dashboard
2. FastAPI Swagger docs `/docs`
3. Pipeline terminal success
4. Evaluation metrics terminal output
5. Pytest passing output

## Notes
This is a portfolio prototype, not a production deployment. A production version should add auth, monitoring, robust event tracking, a real feature store, and online A/B testing.
