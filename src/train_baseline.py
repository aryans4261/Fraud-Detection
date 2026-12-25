from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_prep import load_data, split_data
from src.evaluate import evaluate, print_metrics


def build_baseline():
    """Scaler + logistic regression in ONE pipeline.
    Because they are in one pipeline, the scaler is fitted on training data only
    (no data leakage). class_weight="balanced" makes a missed fraud count more. """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
    ])


if __name__ == "__main__":
    df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    model = build_baseline()
    model.fit(X_train, y_train) # learn from TRAIN only
    val_prob = model.predict_proba(X_val)[:, 1] # probability of fraud (class 1)

    print_metrics("Baseline on VALIDATION at threshold 0.5", evaluate(y_val, val_prob, 0.5))
