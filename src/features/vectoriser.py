from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_union


def get_tfidf():
    # words, word pairs, "!?" and emoticons
    words = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w[\w']+\b|[!?]+|[:;]-?[()DPp]",
    )
    # character n-grams cope with slang and misspellings
    chars = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=3,
        sublinear_tf=True,
    )
    return make_union(words, chars)
