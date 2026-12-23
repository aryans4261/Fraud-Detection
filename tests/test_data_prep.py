from src.data_prep import load_data, split_data


def test_split_sizes_add_up():
    df = load_data()
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_data(df)
    assert len(X_tr) + len(X_va) + len(X_te) == len(df)
    assert len(X_tr) == len(y_tr) and len(X_va) == len(y_va) and len(X_te) == len(y_te)


def test_target_is_not_in_the_inputs():
    df = load_data()
    X_tr, *_ = split_data(df)
    assert "Class" not in X_tr.columns


def test_fraud_rate_is_the_same_in_every_split():
    df = load_data()
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_data(df)
    assert abs(y_tr.mean() - y_te.mean()) < 0.00005
    assert abs(y_va.mean() - y_te.mean()) < 0.00005


def test_split_is_repeatable():
    df = load_data()
    first = split_data(df, seed=42)[0].index
    second = split_data(df, seed=42)[0].index
    assert list(first) == list(second)
