import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier

from src.data_prep import load_data, split_data
from src.evaluate import choose_threshold, evaluate, print_metrics
from src.train_baseline import build_baseline

MODEL_DIR = Path("models")
VERSION = "v1"# change to v2, v3 ... every time you retrain


def build_forest():
    # max_depth and min_samples_leaf keep the trees small, so the saved model file stays small
    return RandomForestClassifier(
        n_estimators=100, max_depth=12, min_samples_leaf=5,
        class_weight="balanced_subsample", n_jobs=-1, random_state=42)


def main():
    df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    candidates = {"logistic_regression": build_baseline(), "random_forest": build_forest()}

    # 1. Train every candidate on TRAIN, compare them on VALIDATION
    scores = {}
    for name, model in candidates.items():
        model.fit(X_train, y_train)
        val_prob = model.predict_proba(X_val)[:, 1]
        scores[name] = evaluate(y_val, val_prob)["pr_auc"]
        print(f"{name}: validation PR-AUC = {scores[name]:.4f}")

    best_name = max(scores, key=scores.get)
    best = candidates[best_name]
    print(f"\nBest model (highest validation PR-AUC): {best_name}")

    # 2. Choose the decision threshold on VALIDATION
    val_prob = best.predict_proba(X_val)[:, 1]
    threshold = choose_threshold(y_val, val_prob)
    val_metrics = evaluate(y_val, val_prob, threshold)
    print_metrics("VALIDATION (threshold chosen here)", val_metrics)

    # 3. The TEST set is used exactly once, with the threshold already fixed
    test_prob = best.predict_proba(X_test)[:, 1]
    test_metrics = evaluate(y_test, test_prob, threshold)
    print_metrics("TEST (final score, used once)", test_metrics)

    # 4. Save the model and everything the API needs to use it correctly
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(best, MODEL_DIR / "model.joblib", compress=3)
    metadata = {
        "model_version": VERSION,
        "model_name": best_name,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "threshold": threshold,
        "feature_columns": list(X_train.columns),
        "reference_flagged_rate": float((val_prob >= threshold).mean()),
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"\nSaved model {VERSION} ({best_name}) to {MODEL_DIR}/")


if __name__ == "__main__":
    main()
