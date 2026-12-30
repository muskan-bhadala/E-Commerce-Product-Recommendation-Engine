from fastapi import FastAPI, Query
from src.recommender import recommend
app=FastAPI(title="E-Commerce Product Recommendation Engine",version="1.0.0",description="Hybrid candidate generation + ML ranking demo.")
@app.get("/")
def root(): return {"message":"E-Commerce Recommender API","docs":"/docs"}
@app.get("/recommend")
def recommendation(user_id:str="U001",recent_item:str|None=None,k:int=Query(12,ge=1,le=50),explore:float=Query(.1,ge=0,le=1)):
    result=recommend(user_id,recent_item,k,explore)
    result["t_ms"]=0
    return result
