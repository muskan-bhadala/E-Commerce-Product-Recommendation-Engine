from pathlib import Path
import numpy as np
import pandas as pd
from src.generate_data import ROOT
from src.recommender import recommend

def metrics(k=10):
    test=pd.read_csv(ROOT/"data"/"processed"/"test.csv")
    truth=test[test.event.isin(["cart","purchase"])].groupby("user_id").item_id.apply(set).to_dict()
    recalls=[]; ndcgs=[]
    for uid,actual in truth.items():
        pred=[x["item_id"] for x in recommend(uid,k=k,explore=0)["items"]][:k]
        hits=[1 if item in actual else 0 for item in pred]
        recalls.append(sum(hits)/max(1,len(actual)))
        dcg=sum(hit/np.log2(i+2) for i,hit in enumerate(hits))
        idcg=sum(1/np.log2(i+2) for i in range(min(len(actual),k)))
        ndcgs.append(dcg/(idcg or 1))
    return {"Recall@10":float(np.mean(recalls)) if recalls else 0.0,"NDCG@10":float(np.mean(ndcgs)) if ndcgs else 0.0,"users_evaluated":len(recalls)}
if __name__=="__main__": print(metrics())
