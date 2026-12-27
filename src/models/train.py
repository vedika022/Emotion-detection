from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src.features.vectoriser import get_tfidf


def train(X_train, y_train):
    model = Pipeline([
        ("vect", get_tfidf()),
        ("clf", LogisticRegression(max_iter=2000)),
    ])

    search = GridSearchCV(
        model,
        param_grid={
            "clf__C": [0.1, 0.3, 1],
            "clf__class_weight": ["balanced", None],
        },
        scoring="f1_macro",
        cv=StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42),
        verbose=2,
    )
    # groups keeps identical tweets in the same fold
    search.fit(X_train, y_train, groups=X_train)

    print("Best parameters:", search.best_params_)
    print("Best CV macro F1:", round(search.best_score_, 3))

    return search.best_estimator_
