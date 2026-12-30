from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def test_raw_data_contract():
    items=pd.read_csv(ROOT/"data/raw/items.csv")
    events=pd.read_csv(ROOT/"data/raw/events.csv")
    assert {"item_id","title","category","brand","price","desc_text","tags"} <= set(items.columns)
    assert {"user_id","item_id","event","ts"} <= set(events.columns)
    assert set(events.event.unique()) <= {"view","cart","purchase"}
def test_model_artifacts_exist():
    assert (ROOT/"models/ranker.joblib").exists()
    assert (ROOT/"models/content.joblib").exists()
    assert (ROOT/"models/cooccurrence.joblib").exists()
