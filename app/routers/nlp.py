from fastapi import APIRouter, Depends

from app.core.auth import require_api_key
from app.core.storage import log_review
from app.schemas import SentimentRequest, SentimentResponse
from app.services.pipeline import pipeline

router = APIRouter(tags=["NLP"])


@router.post("/analyze-sentiment", response_model=SentimentResponse, dependencies=[Depends(require_api_key)])
async def analyze_sentiment(payload: SentimentRequest):
    sentiment, confidence, all_scores = pipeline.sentiment_analyzer.predict(payload.text)
    log_review(payload.text, sentiment, confidence)

    return SentimentResponse(
        sentiment=sentiment,
        confidence=confidence,
        all_scores=all_scores,
    )
