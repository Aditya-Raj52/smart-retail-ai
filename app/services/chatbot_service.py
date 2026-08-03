"""
Module B3 — Chatbot Basics.

Hybrid approach:
  1. Rule-based: exact/substring keyword matching against each intent's patterns
     (fast, deterministic, handles the common FAQ phrasings directly).
  2. ML fallback: TF-IDF + Logistic Regression intent classifier trained on
     data/intents.json, used when no rule matches confidently.
"""
import json
import os
import random

import joblib
import numpy as np

from app.services.nlp_service import preprocess_text

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
INTENTS_PATH = os.path.join(DATA_DIR, "intents.json")

FALLBACK_RESPONSE = (
    "I'm not fully sure I understood that — could you rephrase, or ask about "
    "orders, returns, shipping, store hours, or say 'human agent' to reach a person?"
)


class ChatbotEngine:
    def __init__(self,
                 model_path: str = os.path.join(MODELS_DIR, "chatbot_model.pkl"),
                 vectorizer_path: str = os.path.join(MODELS_DIR, "chatbot_vectorizer.pkl"),
                 intents_path: str = INTENTS_PATH):
        self.intents_path = intents_path
        self.model_path = model_path
        self.vectorizer_path = vectorizer_path

        with open(intents_path, "r", encoding="utf-8") as f:
            self.intents = json.load(f)["intents"]

        self.responses = {intent["tag"]: intent["responses"] for intent in self.intents}
        self.patterns = {intent["tag"]: [p.lower() for p in intent["patterns"]] for intent in self.intents}

        self.model = None
        self.vectorizer = None
        if os.path.exists(model_path) and os.path.exists(vectorizer_path):
            self.load()

    # -- rule-based stage -----------------------------------------------
    def _rule_match(self, message: str):
        msg = message.lower()
        best_tag, best_score = None, 0.0
        for tag, patterns in self.patterns.items():
            for pattern in patterns:
                pattern_words = set(pattern.split())
                msg_words = set(msg.split())
                if pattern in msg:
                    return tag, 0.95
                overlap = len(pattern_words & msg_words) / max(len(pattern_words), 1)
                if overlap > best_score:
                    best_tag, best_score = tag, overlap
        if best_score >= 0.6:
            return best_tag, best_score
        return None, 0.0

    # -- ML fallback training/inference ----------------------------------
    def train(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        texts, labels = [], []
        for intent in self.intents:
            for pattern in intent["patterns"]:
                texts.append(preprocess_text(pattern))
                labels.append(intent["tag"])

        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=2000)
        X = vectorizer.fit_transform(texts)
        clf = LogisticRegression(max_iter=1000)
        clf.fit(X, labels)

        self.vectorizer = vectorizer
        self.model = clf

    def save(self):
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        joblib.dump(self.model, self.model_path)
        joblib.dump(self.vectorizer, self.vectorizer_path)

    def load(self):
        self.model = joblib.load(self.model_path)
        self.vectorizer = joblib.load(self.vectorizer_path)

    def _ml_predict(self, message: str):
        cleaned = preprocess_text(message)
        X = self.vectorizer.transform([cleaned])
        probs = self.model.predict_proba(X)[0]
        classes = self.model.classes_
        best_idx = int(np.argmax(probs))
        return classes[best_idx], float(probs[best_idx])

    # -- public API --------------------------------------------------------
    def get_reply(self, message: str):
        tag, score = self._rule_match(message)
        method = "rule"

        if tag is None and self.model is not None:
            tag, score = self._ml_predict(message)
            method = "ml_fallback"

        if tag is None or score < 0.35:
            return FALLBACK_RESPONSE, "unknown", float(score), "none"

        reply = random.choice(self.responses.get(tag, [FALLBACK_RESPONSE]))
        return reply, tag, float(score), method
