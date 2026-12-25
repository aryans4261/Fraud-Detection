from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score)


def evaluate(y_true, y_prob, threshold=0.5):
    """Turn probabilities into yes/no decisions at `threshold` and measure them."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),  # ignores the threshold
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def choose_threshold(y_true, y_prob):
    """Pick the threshold with the best F1 score. Call this on VALIDATION data only."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # precision and recall have one extra value at the end, thresholds does not
    p, r = precision[:-1], recall[:-1]
    f1 = 2 * p * r / (p + r + 1e-12)
    return float(thresholds[f1.argmax()])


def print_metrics(title, m):
    print(f"\n=== {title} ===")
    print(f"threshold : {m['threshold']:.4f}")
    print(f"accuracy  : {m['accuracy']:.4f}   (misleading on imbalanced data)")
    print(f"precision : {m['precision']:.4f}   (of the flagged, how many were fraud)")
    print(f"recall    : {m['recall']:.4f}   (of the real frauds, how many we caught)")
    print(f"f1        : {m['f1']:.4f}")
    print(f"pr_auc    : {m['pr_auc']:.4f}")
    print(f"confusion : TN={m['tn']}  FP={m['fp']}  FN={m['fn']}  TP={m['tp']}")
