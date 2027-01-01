from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.data.clean import clean

MODEL_PATH_lr = Path(__file__).parent / "models" / "Logistic_Regression.joblib"
MODEL_PATH_xgb = Path(__file__).parent / "models" / "XG_boost.joblib"

st.title("Emotion detector")

text = st.text_area("Type a tweet or a short sentence", max_chars=280)

model_choice = st.radio("which model?", ["Logistic Regression", "XG Boost"], horizontal=True)


@st.cache_resource
def load_model(model_choice):
    if model_choice == "Logistic Regression" : 
        MODEL_PATH = MODEL_PATH_lr
    elif model_choice == 'XG Boost' : 
        MODEL_PATH = MODEL_PATH_xgb

    if not MODEL_PATH.exists():
        st.error("No saved model found. Run `python pipeline.py` first.")
        st.stop()

    return joblib.load(MODEL_PATH)


if st.button("Detect emotion", type="primary"):
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        model = load_model(model_choice)
        le = joblib.load("models/label_encoder.joblib")

        # same cleaning as in training
        cleaned = clean(pd.DataFrame({"content": [text], "sentiment": ["neutral"]}))
        probs = pd.Series(
            model.predict_proba(cleaned["content"])[0],
            index=le.inverse_transform(model.classes_)
        ).sort_values(ascending=False)

        st.subheader(f"Prediction: {probs.index[0]}")
        st.bar_chart(probs)
        st.caption("Scores are model estimates and can be wrong.")
        st.write(f"Model used : {model_choice}")