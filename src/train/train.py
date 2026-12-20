from src.train.tune import tune


def train(X,y) :

    grid_search = tune()

    grid_search.fit(X,y)

    best_model =  grid_search.best_estimator_

    print("Training done")

    return best_model