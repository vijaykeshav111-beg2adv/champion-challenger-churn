from pydantic import BaseModel


class PredictionRequest(BaseModel):
    Age: float
    Gender: str
    Tenure: float
    Usage_Frequency: float
    Support_Calls: float
    Payment_Delay: float
    Subscription_Type: str
    Contract_Length: str
    Total_Spend: float
    Last_Interaction: float


class PredictionResponse(BaseModel):
    request_id: str
    prediction: int
    probability: float
    model_used: str
    model_name: str
    timestamp: str


class FeedbackRequest(BaseModel):
    request_id: str
    actual: int