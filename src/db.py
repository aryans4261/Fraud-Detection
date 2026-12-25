import os
from datetime import datetime, timezone

from sqlalchemy import (JSON, Boolean, Column, DateTime, Float, Index, Integer,
                        String, create_engine)
from sqlalchemy.orm import declarative_base
from sqlalchemy.pool import StaticPool

# Change the password/db name, or set the DATABASE_URL environment variable instead
DEFAULT_DATABASE_URL = "mysql+pymysql://root:password@localhost:3306/fraud_db"

Base = declarative_base()


def utc_now():
    return datetime.now(timezone.utc).replace(tzinfo=None)   # store UTC, no timezone attached


class Prediction(Base):
    """One row per scored transaction."""
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    features = Column(JSON, nullable=False)              # the full request, for auditing
    amount = Column(Float(53), nullable=False)          # Float(53) = double precision
    fraud_probability = Column(Float(53), nullable=False)
    is_fraud = Column(Boolean, nullable=False)
    threshold = Column(Float(53), nullable=False)
    model_version = Column(String(50), nullable=False)   # which model made this decision
    created_at = Column(DateTime, nullable=False, default=utc_now)

    __table_args__ = (
        Index("ix_predictions_created_at", "created_at"),
        Index("ix_predictions_is_fraud", "is_fraud"),
    )


class ModelVersion(Base):
    """One row per trained model, so every prediction can be traced back to it."""
    __tablename__ = "model_versions"

    version = Column(String(50), primary_key=True)
    model_name = Column(String(100))
    trained_at = Column(String(40))
    threshold = Column(Float)
    val_precision = Column(Float)
    val_recall = Column(Float)
    val_f1 = Column(Float)
    val_pr_auc = Column(Float)


def make_engine(database_url=None):
    url = database_url or os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)
    if url.startswith("sqlite"):
        # lets the automated tests use a throwaway in-memory database
        return create_engine(url, connect_args={"check_same_thread": False}, poolclass=StaticPool)
    return create_engine(url, pool_pre_ping=True)


def init_db(engine):
    """Create the tables if they do not exist yet."""
    Base.metadata.create_all(engine)


def register_model_version(session_factory, metadata):
    """Insert (or update) the row describing the loaded model."""
    vm = metadata["validation_metrics"]
    with session_factory() as session:
        session.merge(ModelVersion(
            version=metadata["model_version"], model_name=metadata["model_name"],
            trained_at=metadata["trained_at"], threshold=metadata["threshold"],
            val_precision=vm["precision"], val_recall=vm["recall"],
            val_f1=vm["f1"], val_pr_auc=vm["pr_auc"]))
        session.commit()
