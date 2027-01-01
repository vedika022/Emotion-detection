from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.data.clean import clean

MODEL_PATH_lr = Path(__file__).parent / "models" / "emotion_model_lr.joblib"
MODEL_PATH_xgb = Path(__file__).parent / "models" / "emotion_model_xgb.joblib"

st.title("Emotion detector")



text = st.text_area("Type a tweet or a short sentence", max_chars=280)

model_choice = st.radio("which model?", ["Logistic Regression", "XG Boost"], horizontal=True)

if model_choice == "Logistic Regression" : 
    MODEL_PATH =   MODEL_PATH_lr
else :
    MODEL_PATH = MODEL_PATH_xgb

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error("No saved model found. Run `python pipeline.py` first.")
    st.stop()

if st.button("Detect emotion", type="primary"):
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        model = load_model()
        # same cleaning as in training
        cleaned = clean(pd.DataFrame({"content": [text], "sentiment": ["neutral"]}))
        probs = pd.Series(
            model.predict_proba(cleaned["content"])[0], index=model.classes_
        ).sort_values(ascending=False)

        st.subheader(f"Prediction: {probs.index[0]}")
        st.bar_chart(probs)
        st.caption("Scores are model estimates and can be wrong.")
        st.write(f"Model used : {model_choice}")