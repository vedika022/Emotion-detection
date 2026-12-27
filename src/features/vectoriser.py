from sklearn.feature_extraction.text import TfidfVectorizer
from src.features.preprocess import tokenizer_porter

def get_tfidf():
        
        return TfidfVectorizer(
        strip_accents=None,
        lowercase=False,
        preprocessor=None,
        ngram_range=(1,2),
        tokenizer=tokenizer_porter
    )