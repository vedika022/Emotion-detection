from src.features.preprocess import tokenizer, tokenizer_porter
from src.features.vectoriser import get_tfidf
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

def get_pipeline():

    tfidf = get_tfidf()

    model = Pipeline([
        ('vect', tfidf),
        ('clf', LinearSVC())
        ])

    return model