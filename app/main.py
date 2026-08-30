from fastapi import FastAPI, HTTPException
from datetime import datetime, timezone
import uuid

from app.core.router import choose_model
from app.core.schema import (
    PredictionRequest,
    PredictionResponse,
    FeedbackRequest
)

from app.services.predictor import predict
from app.services.logger import (
    init_db,
    log_prediction,
    add_feedback
)


app = FastAPI(
    title="Customer Churn Champion Challenger API",
    version="1.0.0"
)


init_db()


@app.get("/")
def home():
    return {
        "message": "Customer Churn API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post(
    "/predict",
    response_model=PredictionResponse
)
def make_prediction(
    request: PredictionRequest
):

    model_used = choose_model()

    result = predict(
        request.model_dump(),
        model_used
    )

    request_id = str(
        uuid.uuid4()
    )

    timestamp = datetime.now(
        timezone.utc
    ).isoformat()

    log_prediction(
        request_id=request_id,
        model_used=model_used,
        model_name=result["model_name"],
        prediction=result["prediction"],
        probability=result["probability"]
    )

    return {
        "request_id": request_id,
        "prediction": result["prediction"],
        "probability": result["probability"],
        "model_used": model_used,
        "model_name": result["model_name"],
        "timestamp": timestamp
    }


@app.post("/feedback")
def feedback(
    request: FeedbackRequest
):

    if request.actual not in [0, 1]:

        raise HTTPException(
            status_code=400,
            detail="actual must be 0 or 1"
        )

    success = add_feedback(
        request.request_id,
        request.actual
    )

    if not success:

        raise HTTPException(
            status_code=404,
            detail="request_id not found"
        )

    return {
        "message": "Feedback recorded",
        "request_id": request.request_id,
        "actual": request.actual
    }