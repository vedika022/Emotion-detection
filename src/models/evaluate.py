from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    f1_score,
    matthews_corrcoef,
)


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)

    print(classification_report(y_test, y_pred))
    print("Macro F1:", round(f1_score(y_test, y_pred, average="macro"), 3))
    print("Balanced accuracy:", round(balanced_accuracy_score(y_test, y_pred), 3))
    print("MCC:", round(matthews_corrcoef(y_test, y_pred), 3))