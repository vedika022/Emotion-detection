# Install dependencies as needed:
# pip install kagglehub[pandas-datasets]
import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd

def download(path):
# Set the path to the file you'd like to load
# Load the latest version
    file_path = "tweet_emotions.csv"
    df = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "pashupatigupta/emotion-detection-from-text",
    file_path,  pandas_kwargs={"encoding": "latin-1"})
    df.to_csv(path)
    print("Data downloaded successfully ! ")

    return df