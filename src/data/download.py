# Install dependencies as needed:
# pip install kagglehub[pandas-datasets]
import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd
from pathlib import Path

def download(path):

    path = Path(path)
    if path.exists():
        df = pd.read_csv(path)
        print("Dataset downloaded !")
        return pd.read_csv(path)

    file_path = "tweet_emotions.csv"
    df = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "pashupatigupta/emotion-detection-from-text",
    file_path,  pandas_kwargs={"encoding": "latin-1"})
    df.to_csv(path, index = False)
    print("Data downloaded successfully ! ")

    return df