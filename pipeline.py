from src.data.download import download
from src.data.clean import clean
from src.data.split import split
from src.train.train import train

# download
df = download("data/raw_data.csv")

# basic clean
cleaned_df = clean(df)

# feature selection
X = cleaned_df['content']
y = cleaned_df['sentiment']

# split 
X_train, X_test, y_train, y_test = split(X,y)

# preprocess : tockenise, tfidf

# train
model = train(X_train,y_train)

