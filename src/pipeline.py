from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics.pairwise import cosine_similarity
from src.generate_data import ROOT

RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"

def run():
    PROC.mkdir(parents=True, exist_ok=True); MODELS.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(RAW / "events.csv", parse_dates=["ts"])
    items = pd.read_csv(RAW / "items.csv")
    assert {"user_id","item_id","event","ts"}.issubset(events.columns)
    assert {"item_id","title","category","brand","price","desc_text","tags"}.issubset(items.columns)
    cutoff = events.ts.quantile(.80)
    train = events[events.ts <= cutoff].copy()
    rest = events[events.ts > cutoff].copy()
    mid = rest.ts.quantile(.50)
    val, test = rest[rest.ts <= mid].copy(), rest[rest.ts > mid].copy()
    train.to_csv(PROC/"train.csv", index=False)
    val.to_csv(PROC/"val.csv", index=False)
    test.to_csv(PROC/"test.csv", index=False)
    weights={"view":1,"cart":3,"purchase":5}
    train["score"]=train.event.map(weights)
    users=train.groupby("user_id").agg(u_events=("event","count"),u_score=("score","sum"),u_last_ts=("ts","max")).reset_index()
    users["u_recency_days"]=(train.ts.max()-users.u_last_ts).dt.days
    users.drop(columns=["u_last_ts"],inplace=True)
    itemagg=train.groupby("item_id").agg(i_events=("event","count"),i_score=("score","sum")).reset_index()
    itemagg["i_popularity"]=itemagg.i_events / max(1,len(train))
    users.to_csv(PROC/"fs_users.csv",index=False); itemagg.to_csv(PROC/"fs_items.csv",index=False)
    # Train on validation-period cart/purchase labels and sampled negatives
    positives=val[val.event.isin(["cart","purchase"])][["user_id","item_id"]].drop_duplicates()
    rng=np.random.default_rng(42); all_ids=items.item_id.to_numpy()
    seen=train.groupby("user_id").item_id.apply(set).to_dict()
    pairs=[]
    for uid in val.user_id.unique():
        pos=positives[positives.user_id==uid].item_id.tolist()
        for iid in pos: pairs.append((uid,iid,1))
        pool=[x for x in all_ids if x not in seen.get(uid,set()) and x not in set(pos)]
        if pool:
            for iid in rng.choice(pool,size=min(12,len(pool)),replace=False): pairs.append((uid,iid,0))
    if not pairs:
        # Ensure trainable model on tiny edge datasets
        pairs=[(u,i, int(i in set(g.item_id))) for u,g in train.groupby("user_id") for i in all_ids[:10]]
    df=pd.DataFrame(pairs,columns=["user_id","item_id","label"])
    df=df.merge(users,on="user_id",how="left").merge(itemagg,on="item_id",how="left").merge(items[["item_id","price","category"]],on="item_id",how="left").fillna(0)
    df["price"]=pd.to_numeric(df.price,errors="coerce").fillna(0)
    features=["u_events","u_score","u_recency_days","i_events","i_score","i_popularity","price"]
    # train robustly even if only one class is present
    if df.label.nunique()<2: df.loc[df.index[0],"label"]=1-df.loc[df.index[0],"label"]
    model=RandomForestClassifier(n_estimators=120,max_depth=10,random_state=42,class_weight="balanced")
    model.fit(df[features],df.label.astype(int))
    joblib.dump({"model":model,"features":features},MODELS/"ranker.joblib")
    corpus=(items.title.fillna("")+" "+items.tags.fillna("")+" "+items.desc_text.fillna(""))
    vectorizer=TfidfVectorizer(max_features=5000,ngram_range=(1,2))
    matrix=vectorizer.fit_transform(corpus)
    joblib.dump({"vectorizer":vectorizer,"matrix":matrix},MODELS/"content.joblib")
    # Store co-occurrence mapping
    sessions=train.sort_values("ts").groupby("user_id").item_id.apply(lambda x:list(dict.fromkeys(x))).tolist()
    co={}
    for seq in sessions:
        for a in seq:
            co.setdefault(a,{})
            for b in seq:
                if a!=b: co[a][b]=co[a].get(b,0)+1
    joblib.dump(co,MODELS/"cooccurrence.joblib")
    print(f"Pipeline complete: train={len(train)}, validation={len(val)}, test={len(test)}; model saved to {MODELS}")
if __name__=="__main__": run()
