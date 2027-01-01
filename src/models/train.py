from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from src.features.vectoriser import get_tfidf
import xgboost
from sklearn.linear_model import LogisticRegression

def lr():
    
    model = Pipeline([
        ("vect", get_tfidf()),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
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
        n_jobs=-1,
    )
    return search

def xgb():
    tfidf = get_tfidf()    
    xgb = xgboost.XGBClassifier()
    model = Pipeline([('vect', tfidf),
                           ('clf', xgb)])
    
    search = GridSearchCV(
            model,        
            param_grid = {
                "clf__max_depth": [3, 5],
                "clf__learning_rate": [0.05, 0.01],
                "clf__n_estimators": [400],
                "clf__min_child_weight": [1],
                "clf__subsample": [0.8],
                "clf__colsample_bytree": [0.8],
                "clf__reg_lambda": [1],
            },
            scoring="f1_macro",
            cv=StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=42),
            verbose=2,
            n_jobs=-1
        )
    return search


def train(X_train, y_train,model):

    if model == "0" :
        search = lr()
    elif model == "1" :
        search = xgb()
    
    # groups keeps identical tweets in the same fold
    search.fit(X_train, y_train, groups=X_train)

    print("Best parameters:", search.best_params_)
    print("Best CV macro F1:", round(search.best_score_, 3))

    return search.best_estimator_


