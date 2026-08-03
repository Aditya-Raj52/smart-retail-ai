from typing import Optional

from pydantic import BaseModel, Field


class FaceRecognitionResponse(BaseModel):
    recognized: bool
    customer_id: Optional[str] = None
    confidence: float = Field(..., description="Lower LBPH distance = more confident match")
    message: str


class ProductClassificationResponse(BaseModel):
    category: str
    confidence: float
    all_scores: dict


class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)


class SentimentResponse(BaseModel):
    sentiment: str
    confidence: float
    all_scores: dict


class ChatbotRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=1000)
    customer_id: Optional[str] = None


class ChatbotResponse(BaseModel):
    reply: str
    matched_intent: str
    confidence: float
    method: str = Field(..., description="'rule' or 'ml_fallback'")


class DashboardStats(BaseModel):
    total_visits: int
    unique_customers_recognized: int
    total_reviews_analyzed: int
    sentiment_breakdown: dict
    total_chat_messages: int
    top_intents: dict
