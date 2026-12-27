LABEL_MAP = {
    "happiness": "joy", "fun": "joy", "enthusiasm": "joy", "relief": "joy",
    "sadness": "sadness", "worry": "sadness",
    "anger": "anger", "hate": "anger",
    "neutral": "neutral", "empty": "neutral", "boredom": "neutral",
    "love": "love",
}

def merge_labels(df):
    df = df.copy()
    df["sentiment"] = df["sentiment"].map(LABEL_MAP)  # surprise -> NaN
    return df.dropna(subset=["sentiment"])