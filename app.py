from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.data.clean import clean

MODEL_PATH = Path(__file__).parent / "models" / "emotion_model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("Emotion detector")

if not MODEL_PATH.exists():
    st.error("No saved model found. Run `python pipeline.py` first.")
    st.stop()

text = st.text_area("Type a tweet or a short sentence", max_chars=280)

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