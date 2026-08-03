"""
Module B — Natural Language Processing.

B1. Text preprocessing (lowercasing, punctuation removal, stopword removal — regex-based to
    keep the dependency footprint light and avoid downloading spaCy/NLTK corpora at runtime).
B2. Sentiment analysis: TF-IDF + Logistic Regression, trained on data/reviews.csv.
"""
import os
import re
import string

import joblib
import numpy as np

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "for", "with", "at", "by", "this", "that", "these", "those",
    "it", "its", "i", "my", "me", "we", "our", "you", "your", "as", "so", "just", "very",
    "will", "would", "can", "could", "not", "do", "does", "did", "have", "has", "had",
}


def preprocess_text(text: str) -> str:
    text = text.lower()
    text = re.sub(rf"[{re.escape(string.punctuation)}]", " ", text)
    text = re.sub(r"\d+", " ", text)
    tokens = [t for t in text.split() if t not in STOPWORDS and len(t) > 1]
    return " ".join(tokens)


class SentimentAnalyzer:
    def __init__(self,
                 model_path: str = os.path.join(MODELS_DIR, "sentiment_model.pkl"),
                 vectorizer_path: str = os.path.join(MODELS_DIR, "vectorizer.pkl")):
        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        self.model = None
        self.vectorizer = None
        if os.path.exists(model_path) and os.path.exists(vectorizer_path):
            self.load()

    def train(self, texts, labels):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        cleaned = [preprocess_text(t) for t in texts]
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=3000)
        X = vectorizer.fit_transform(cleaned)

        clf = LogisticRegression(max_iter=1000, C=2.0)
        clf.fit(X, labels)

        self.vectorizer = vectorizer
        self.model = clf
        return clf

    def save(self):
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        joblib.dump(self.model, self.model_path)
        joblib.dump(self.vectorizer, self.vectorizer_path)

    def load(self):
        self.model = joblib.load(self.model_path)
        self.vectorizer = joblib.load(self.vectorizer_path)

    def predict(self, text: str):
        if self.model is None or self.vectorizer is None:
            raise RuntimeError("SentimentAnalyzer model not loaded/trained.")
        cleaned = preprocess_text(text)
        X = self.vectorizer.transform([cleaned])
        probs = self.model.predict_proba(X)[0]
        classes = self.model.classes_
        best_idx = int(np.argmax(probs))
        all_scores = {cls: float(p) for cls, p in zip(classes, probs)}
        return classes[best_idx], float(probs[best_idx]), all_scores
