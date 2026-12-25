#Phase 3 + 4
from datetime import datetime
from typing import Dict, Optional

from pydantic import BaseModel, ConfigDict, Field


class TransactionIn(BaseModel):
    """One transaction. Field names match the training columns exactly."""
    Time: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(ge=0, description="Transaction amount, cannot be negative")


class PredictionOut(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    id: Optional[int] = None
    fraud_probability: float
    is_fraud: bool
    threshold: float
    model_version: str


class PredictionRecord(BaseModel):
    """A stored prediction, read back from the database."""
    model_config = ConfigDict(protected_namespaces=(), from_attributes=True)

    id: int
    amount: float
    fraud_probability: float
    is_fraud: bool
    threshold: float
    model_version: str
    created_at: datetime


class StatsOut(BaseModel):
    total_predictions: int
    flagged: int
    flagged_rate: float
    avg_fraud_probability: float
    by_model_version: Dict[str, int]
