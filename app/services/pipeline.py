"""
Module C1 — Unified Pipeline.

Wraps all three model families (face recognition, product classifier,
sentiment/chatbot) behind a single object that loads every model exactly
once, at application startup, and is shared across requests.
"""
from app.services.chatbot_service import ChatbotEngine
from app.services.cv_service import FaceRecognizer, ProductClassifier
from app.services.nlp_service import SentimentAnalyzer


class Pipeline:
    def __init__(self):
        self.face_recognizer: FaceRecognizer = FaceRecognizer()
        self.product_classifier: ProductClassifier = ProductClassifier()
        self.sentiment_analyzer: SentimentAnalyzer = SentimentAnalyzer()
        self.chatbot: ChatbotEngine = ChatbotEngine()

    def ready(self) -> dict:
        return {
            "face_recognizer": self.face_recognizer._trained,
            "product_classifier": self.product_classifier.model is not None,
            "sentiment_analyzer": self.sentiment_analyzer.model is not None,
            "chatbot": self.chatbot.model is not None,
        }


# Singleton instance, created once and reused by all routers.
pipeline = Pipeline()
