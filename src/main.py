import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from src.model_loader import load_model, score
from src.schemas import PredictionOut, TransactionIn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fraud_api")


def create_app(model_dir=None):
    model_dir = Path(model_dir or os.getenv("MODEL_DIR", "models"))

    @asynccontextmanager
    async def lifespan(app):
        app.state.bundle = load_model(model_dir)     # load the model ONCE, at startup
        logger.info("Loaded model %s", app.state.bundle.version)
        yield

    app = FastAPI(title="Fraud Detection API", version="1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": app.state.bundle.version}

    @app.post("/predict", response_model=PredictionOut)
    def predict(tx: TransactionIn):
        bundle = app.state.bundle
        probability, flagged = score(bundle, tx.model_dump())
        logger.info("scored amount=%.2f probability=%.4f flagged=%s", tx.Amount, probability, flagged)
        return PredictionOut(
            fraud_probability=probability, is_fraud=flagged,
            threshold=bundle.threshold, model_version=bundle.version)

    return app


app = create_app()
