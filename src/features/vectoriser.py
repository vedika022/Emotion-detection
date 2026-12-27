from sklearn.feature_extraction.text import TfidfVectorizer

def get_tfidf():
        
        return TfidfVectorizer(
        strip_accents=None,
        lowercase=False,
        preprocessor=None,
        ngram_range=(1,2)
    )