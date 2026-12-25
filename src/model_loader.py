import json
from pathlib import Path

import joblib
import pandas as pd


class ModelBundle:
    """The model plus everything needed to use it correctly."""

    def __init__(self, model, metadata):
        self.model = model
        self.metadata = metadata
        self.feature_columns = metadata["feature_columns"]   # exact training column order
        self.threshold = metadata["threshold"]
        self.version = metadata["model_version"]


def load_model(model_dir="models"):
    model_dir = Path(model_dir)
    model = joblib.load(model_dir / "model.joblib")
    metadata = json.loads((model_dir / "metadata.json").read_text())
    return ModelBundle(model, metadata)


def score(bundle, features):
    """Return (fraud_probability, is_fraud) for one transaction given as a dict."""
    # one-row table, columns in the same order the model was trained on
    row = pd.DataFrame([features], columns=bundle.feature_columns)
    probability = float(bundle.model.predict_proba(row)[0, 1])
    return probability, probability >= bundle.threshold
