from typing import Optional
from pydantic import BaseModel, ConfigDict, Field

class CustomerFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0, le=120)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0, le=100000)
    TotalCharges: Optional[float] = Field(default=None, ge=0, le=10000000)

class PredictionResponse(BaseModel):
    churn_probability: float
    predicted_churn: bool
    decision_threshold: float
    fallback_used: bool
