"""Phase 5: a very simple drift check.
Compares the share of transactions the API flagged recently with the share the
model flagged on the validation set when it was trained.
Run:  python -m src.drift_check
"""
import json
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from src.db import Prediction, make_engine


def main(last_n=500):
    metadata = json.loads(Path("models/metadata.json").read_text())
    reference = metadata["reference_flagged_rate"]

    Session = sessionmaker(bind=make_engine())
    with Session() as session:
        rows = session.scalars(
            select(Prediction).order_by(Prediction.id.desc()).limit(last_n)).all()

    if not rows:
        print("No predictions stored yet.")
        return

    recent = sum(1 for r in rows if r.is_fraud) / len(rows)
    print(f"Model version          : {metadata['model_version']}")
    print(f"Flagged rate (training): {reference:.4%}")
    print(f"Flagged rate (last {len(rows)}): {recent:.4%}")

    # Simple rule of thumb: warn if the rate moved by more than 3x in either direction
    if reference > 0 and (recent > 3 * reference or recent < reference / 3):
        print("WARNING: the flagged rate has moved a lot. Check the incoming data; consider retraining.")
    else:
        print("OK: no large shift in the flagged rate.")


if __name__ == "__main__":
    main()
