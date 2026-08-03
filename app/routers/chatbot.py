from fastapi import APIRouter, Depends

from app.core.auth import require_api_key
from app.core.storage import log_chat
from app.schemas import ChatbotRequest, ChatbotResponse
from app.services.pipeline import pipeline

router = APIRouter(tags=["Chatbot"])


@router.post("/chatbot", response_model=ChatbotResponse, dependencies=[Depends(require_api_key)])
async def chatbot_reply(payload: ChatbotRequest):
    reply, matched_intent, confidence, method = pipeline.chatbot.get_reply(payload.message)
    log_chat(payload.customer_id, payload.message, matched_intent, confidence, method)

    return ChatbotResponse(
        reply=reply,
        matched_intent=matched_intent,
        confidence=confidence,
        method=method,
    )
