import re
import html
import pandas as pd

def clean(df) :

    # decode html
    df['content'] = df['content'].apply(html.unescape)

    df['content'] = df['content'].str.replace("’", "'", regex=False)
    df['content'] = df['content'].replace("<3", " love ")
    df['content'] = df['content'].replace(":)", " smile ")
    df['content'] = df['content'].replace(":(", " sad ")

    # replace urls with a tocken 
    df['content'] = df['content'].str.replace(r'https?://\S+|www\.\S+',' URL ',regex=True)

    # replace @ mentions with a tocken
    df['content'] = df['content'].str.replace(r'@\w+',' USER ',regex=True )

    # whitespace
    df['content'] = df['content'].str.replace(r'\s+',' ',regex=True).str.strip()


    # df.to_csv('data/cleaned.csv',index = False)

    print("Data Cleaned !")

    return df 