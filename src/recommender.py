from pathlib import Path
import random
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity
from src.generate_data import ROOT

RAW=ROOT/"data"/"raw"; PROC=ROOT/"data"/"processed"; MODELS=ROOT/"models"
def recommend(user_id="U001", recent_item=None, k=12, explore=0.1):
    items=pd.read_csv(RAW/"items.csv")
    users=pd.read_csv(PROC/"fs_users.csv")
    agg=pd.read_csv(PROC/"fs_items.csv")
    bundle=joblib.load(MODELS/"ranker.joblib"); model=bundle["model"]; features=bundle["features"]
    co=joblib.load(MODELS/"cooccurrence.joblib")
    content=joblib.load(MODELS/"content.joblib"); vectorizer=content["vectorizer"]; matrix=content["matrix"]
    cand=set(items.item_id.tolist())
    if recent_item and recent_item in co:
        cand.update([x for x,_ in sorted(co[recent_item].items(),key=lambda p:-p[1])[:30]])
    if recent_item in set(items.item_id):
        idx=items.index[items.item_id==recent_item][0]
        sims=cosine_similarity(matrix[idx],matrix).ravel()
        cand.update(items.iloc[np.argsort(sims)[::-1][:30]].item_id.tolist())
    user=users[users.user_id==user_id]
    frame=pd.DataFrame({"user_id":user_id,"item_id":list(cand)}).merge(users,on="user_id",how="left").merge(agg,on="item_id",how="left").merge(items[["item_id","price","category","brand","title"]],on="item_id",how="left").fillna(0)
    scores=model.predict_proba(frame[features])[:,1]
    frame["score"]=scores
    # Exploration: promote a random item occasionally
    if random.random()<float(np.clip(explore,0,1)) and len(frame):
        idx=random.randrange(len(frame)); frame.loc[idx,"score"] += .25
    frame=frame.sort_values("score",ascending=False)
    result=[]; cat_counts={}
    for row in frame.to_dict("records"):
        cat=str(row["category"])
        if cat_counts.get(cat,0)>=4: continue
        result.append({"item_id":row["item_id"],"title":row["title"],"category":cat,"brand":row["brand"],"price":float(row["price"]),"score":float(row["score"])})
        cat_counts[cat]=cat_counts.get(cat,0)+1
        if len(result)>=int(np.clip(k,1,50)): break
    return {"user_id":user_id,"items":result}
