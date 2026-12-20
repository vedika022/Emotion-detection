from src.model.get_pipeline import get_pipeline
from src.features.preprocess import tokenizer_porter, tokenizer
from sklearn.model_selection import GridSearchCV

def tune() :

    model = get_pipeline()

    param_grid = { 'vect__lowercase':[True,False],
                   'vect__tokenizer' : [tokenizer,tokenizer_porter],
                    'vect__ngram_range' : [(1,1), (1,2), (2,2)],
                    'vect__norm' : ['l1','l2'],
                    'clf__penalty' : ['l1','l2'],
                    'clf__C' : [1,10]}

    gridsearch = GridSearchCV(model, param_grid,cv=5,scoring='f1_macro', verbose=2,n_jobs=-1)

    return gridsearch