from sklearn.model_selection import GroupShuffleSplit
from src.features.labels import merge_labels
from src.features.preprocess import handle_conflicts

def split(df):
    df = merge_labels(df)

    # Split while keeping identical texts in the same set
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(df, groups=df['content'])
    )

    train_df = df.iloc[train_idx].copy()
    test_df = df.iloc[test_idx].copy()

    # Handle conflicting labels only in training data
    train_df = handle_conflicts(train_df)

    # Separate features and target
    X_train = train_df['content']
    y_train = train_df['sentiment']

    X_test = test_df['content']
    y_test = test_df['sentiment']

   
    print("Data splitting done !")
    return X_train, X_test, y_train, y_test