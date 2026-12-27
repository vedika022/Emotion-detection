from nltk.stem.porter import PorterStemmer

porter = PorterStemmer()

def tokenizer(text) :
    return text.split()


def tokenizer_porter(text) :
    porter = PorterStemmer()
    return [porter.stem(word) for word in text.split()]

def handle_conflicts(df):
        conflicts = df.groupby("content")["sentiment"].nunique()

        conflicting_texts = conflicts[conflicts > 1].index

        def get_majority(labels):
            counts = labels.value_counts()
            winners = counts[counts == counts.max()].index

            return winners[0] if len(winners) == 1 else None

        majority_labels = (
            df[df["content"].isin(conflicting_texts)]
            .groupby("content")["sentiment"]
            .agg(get_majority)
            .dropna()
        )

        mask = df["content"].isin(majority_labels.index)

        df.loc[mask, "sentiment"] = (
            df.loc[mask, "content"].map(majority_labels)
        )
        
        return df
