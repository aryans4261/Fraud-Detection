import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from src.db import (Prediction, init_db, make_engine, register_model_version)
from src.model_loader import load_model, score
from src.schemas import PredictionOut, PredictionRecord, StatsOut, TransactionIn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fraud_api")


def get_db(request: Request):
    """Give each request its own database session and always close it."""
    db = request.app.state.SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_app(model_dir=None, database_url=None):
    model_dir = Path(model_dir or os.getenv("MODEL_DIR", "models"))

    @asynccontextmanager
    async def lifespan(app):
        bundle = load_model(model_dir) # load the model ONCE
        engine = make_engine(database_url)
        init_db(engine)   # create tables if missing
        SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
        register_model_version(SessionLocal, bundle.metadata)
        app.state.bundle = bundle
        app.state.engine = engine
        app.state.SessionLocal = SessionLocal
        logger.info("Loaded model %s", bundle.version)
        yield
        engine.dispose()

    app = FastAPI(title="Fraud Detection API", version="1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": app.state.bundle.version}

    @app.post("/predict", response_model=PredictionOut)
    def predict(tx: TransactionIn, db: Session = Depends(get_db)):
        bundle = app.state.bundle
        features = tx.model_dump()
        probability, flagged = score(bundle, features)

        row = Prediction(
            features=features, amount=tx.Amount, fraud_probability=probability,
            is_fraud=flagged, threshold=bundle.threshold, model_version=bundle.version)
        try:
            db.add(row)
            db.commit()
            db.refresh(row)
        except SQLAlchemyError:
            db.rollback()
            logger.exception("Could not save prediction")
            raise HTTPException(status_code=503, detail="Prediction could not be saved")

        logger.info("id=%s probability=%.4f flagged=%s", row.id, probability, flagged)
        return PredictionOut(
            id=row.id, fraud_probability=probability, is_fraud=flagged,
            threshold=bundle.threshold, model_version=bundle.version)

    @app.get("/predictions/{prediction_id}", response_model=PredictionRecord)
    def get_prediction(prediction_id: int, db: Session = Depends(get_db)):
        row = db.get(Prediction, prediction_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Prediction not found")
        return row

    @app.get("/predictions", response_model=list[PredictionRecord])
    def list_predictions(
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
        flagged_only: bool = False,
        db: Session = Depends(get_db),
    ):
        stmt = select(Prediction).order_by(Prediction.id.desc()).limit(limit).offset(offset)
        if flagged_only:
            stmt = stmt.where(Prediction.is_fraud == True)   # noqa: E712  (lets MySQL use the index)
        return db.scalars(stmt).all()

    @app.get("/stats", response_model=StatsOut)
    def stats(db: Session = Depends(get_db)):
        total = db.scalar(select(func.count(Prediction.id))) or 0
        flagged = db.scalar(
            select(func.count(Prediction.id)).where(Prediction.is_fraud == True)) or 0  # noqa: E712
        avg = db.scalar(select(func.avg(Prediction.fraud_probability))) or 0.0
        per_version = db.execute(
            select(Prediction.model_version, func.count(Prediction.id))
            .group_by(Prediction.model_version)).all()
        return StatsOut(
            total_predictions=total, flagged=flagged,
            flagged_rate=(flagged / total) if total else 0.0,
            avg_fraud_probability=float(avg),
            by_model_version={v: c for v, c in per_version})

    return app


app = create_app()
