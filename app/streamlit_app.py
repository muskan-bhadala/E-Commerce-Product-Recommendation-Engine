import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import streamlit as st
import pandas as pd
from src.recommender import recommend
from src.generate_data import ROOT

st.set_page_config(page_title="E-Commerce Recommender",page_icon="🛍️",layout="wide")
st.title("🛍️ E-Commerce Product Recommendation Engine")
st.caption("Hybrid content + interaction-based recommendations with ML ranking. Synthetic portfolio demo.")
if not (ROOT/"models"/"ranker.joblib").exists():
    st.warning("Model not found. Run pipeline first: python src\\generate_data.py then python src\\pipeline.py")
    st.stop()
catalog=pd.read_csv(ROOT/"data"/"raw"/"items.csv")
left,right=st.columns([1,2])
with left:
    uid=st.text_input("User ID","U001")
    seed=st.selectbox("Recently viewed item (optional)",[""]+catalog.item_id.tolist())
    k=st.slider("Number of recommendations",4,20,12)
    explore=st.slider("Exploration probability",0.0,1.0,0.1,0.05)
    go=st.button("✨ Get Recommendations",type="primary")
with right:
    st.markdown("### Demo controls")
    st.write("Try user IDs such as U001, U010, U025. Seed item enables similar-product candidates.")
    st.metric("Catalog items",len(catalog))
if go:
    result=recommend(uid,seed or None,k,explore)
    st.subheader(f"Recommendations for {result['user_id']}")
    df=pd.DataFrame(result["items"])
    if df.empty: st.info("No results returned.")
    else:
        cols=st.columns(4)
        for i,row in df.iterrows():
            with cols[i%4]:
                st.markdown(f"**{row['title']}**")
                st.caption(f"{row['item_id']} • {row['category']} • {row['brand']}")
                st.write(f"${row['price']:.2f}")
                st.progress(min(max(float(row['score']),0),1))
                st.caption(f"Rank score: {row['score']:.3f}")
        st.dataframe(df,use_container_width=True,hide_index=True)
