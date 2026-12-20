from sklearn.model_selection import train_test_split

def split(X,y) :

    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,shuffle=True, stratify=y, random_state=42)

    print("Data splitting done !")
    return X_train, X_test, y_train, y_test