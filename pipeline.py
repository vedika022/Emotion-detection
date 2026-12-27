from src.data.download import download
from src.data.clean import clean
from src.data.split import split
from src.models.evaluate import evaluate
from src.models.train import train
from pathlib import Path

import joblib

# download
df = download("data/raw_data.csv")

# basic clean
cleaned_df = clean(df)

# split 
X_train, X_test, y_train, y_test = split(cleaned_df)

# train and tune
model = train(X_train, y_train)

# final evaluation on the test set
evaluate(model, X_test, y_test)

# save
Path("models").mkdir(exist_ok=True)
joblib.dump(model, "models/emotion_model.joblib")
print("Model saved !")

