import re
import html

def clean(df) :

    # decode html
    df['content'] = df['content'].apply(html.unescape)

    df['content'] = html.unescape(str(df['content'])).replace("’", "'")
    df['content'] = df['content'].replace("<3", " love ")
    df['content'] = df['content'].replace(":)", " smile ")
    df['content'] = df['content'].replace(":(", " sad ")

    # replace urls with a tocken 
    df['content'] = df['content'].str.replace(r'https?://\S+|www\.\S+',' URL ',regex=True)

    # replace @ mentions with a tocken
    df['content'] = df['content'].str.replace(r'@\w+',' USER ',regex=True )

    # whitespace
    df['content'] = df['content'].str.replace(r'\s+',' ',regex=True).str.strip()

    # Find the most frequent label for each text
    majority_labels = (df.groupby("content")["sentiment"].agg(lambda x: x.value_counts().index[0]))

    # Replace conflicting labels with majority labels
    df["sentiment"] = df["content"].map(majority_labels)

    print("Data Cleaned !")

    return df 