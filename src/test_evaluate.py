import numpy as np

from src.evaluate import choose_threshold, evaluate


def test_evaluate_counts_and_metrics():
    y = np.array([0, 0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.6, 0.3, 0.9, 0.4])
    m = evaluate(y, p, 0.5)
    # predictions at 0.5 are [0, 0, 1, 0, 1, 0]
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 3)
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5


def test_choose_threshold_separates_clean_scores():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    t = choose_threshold(y, p)
    assert 0.3 < t <= 0.8


def test_accuracy_is_high_even_when_nothing_is_caught():
    y = np.array([0] * 99 + [1])
    p = np.zeros(100) # model that never flags fraud
    m = evaluate(y, p, 0.5)
    assert m["accuracy"] == 0.99
    assert m["recall"] == 0.0
