"""
One command to prepare everything the API needs:
  1. Generate synthetic datasets (reviews, product images, face textures)
  2. Train + save the product classifier
  3. Enroll demo customers into the face recognizer
  4. Train + save the sentiment model
  5. Train + save the chatbot ML-fallback model

Run: python scripts/train_all.py
"""
import csv
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts.generate_synthetic_data import (  # noqa: E402
    build_face_images, build_product_images, build_reviews_csv, DEMO_CUSTOMERS,
)
from app.services.cv_service import FaceRecognizer, ProductClassifier, to_grayscale  # noqa: E402
from app.services.nlp_service import SentimentAnalyzer  # noqa: E402
from app.services.chatbot_service import ChatbotEngine  # noqa: E402

DATA_DIR = os.path.join(ROOT, "data")
MODELS_DIR = os.path.join(ROOT, "app", "models")


def step(msg):
    print(f"\n=== {msg} ===")


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    # 1. Synthetic data
    step("Generating synthetic datasets")
    build_reviews_csv(os.path.join(DATA_DIR, "reviews.csv"))
    build_product_images(os.path.join(DATA_DIR, "products"))
    build_face_images(os.path.join(DATA_DIR, "faces"))

    # 2. Product classifier
    step("Training product classifier")
    products_dir = os.path.join(DATA_DIR, "products")
    pairs = []
    for cls in sorted(os.listdir(products_dir)):
        cls_dir = os.path.join(products_dir, cls)
        if not os.path.isdir(cls_dir):
            continue
        for fname in os.listdir(cls_dir):
            img = cv2.imread(os.path.join(cls_dir, fname))
            if img is not None:
                pairs.append((img, cls))
    print(f"Loaded {len(pairs)} product training images across "
          f"{len(set(l for _, l in pairs))} classes")

    clf = ProductClassifier()
    clf.train(pairs)
    clf.save()
    print(f"Saved product classifier -> {clf.model_path}")

    # quick training-set accuracy sanity check
    correct = 0
    for img, label in pairs:
        pred, _, _ = clf.predict(img)
        correct += int(pred == label)
    print(f"Training-set accuracy: {correct/len(pairs):.2%}")

    # 3. Face recognizer enrollment
    step("Enrolling demo customers into face recognizer")
    faces_dir = os.path.join(DATA_DIR, "faces")
    customer_images = {}
    for cust in DEMO_CUSTOMERS:
        cust_dir = os.path.join(faces_dir, cust)
        imgs = []
        for fname in sorted(os.listdir(cust_dir)):
            img = cv2.imread(os.path.join(cust_dir, fname), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                imgs.append(img)
        customer_images[cust] = imgs
        print(f"  {cust}: {len(imgs)} enrollment images")

    fr = FaceRecognizer()
    fr.enroll_from_images(customer_images)
    fr.save()
    print(f"Saved face recognizer -> {fr.model_path}")

    # 4. Sentiment model
    step("Training sentiment model")
    texts, labels = [], []
    with open(os.path.join(DATA_DIR, "reviews.csv"), newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            texts.append(row["review"])
            labels.append(row["sentiment"])
    print(f"Loaded {len(texts)} labeled reviews")

    sa = SentimentAnalyzer()
    sa.train(texts, labels)
    sa.save()
    print(f"Saved sentiment model -> {sa.model_path}")

    # quick holdout-free sanity check
    correct = 0
    for t, y in zip(texts, labels):
        pred, _, _ = sa.predict(t)
        correct += int(pred == y)
    print(f"Training-set accuracy: {correct/len(texts):.2%}")

    # 5. Chatbot ML fallback
    step("Training chatbot ML-fallback classifier")
    bot = ChatbotEngine()
    bot.train()
    bot.save()
    print(f"Saved chatbot model -> {bot.model_path}")

    step("All models trained and saved. You can now run:  uvicorn app.main:app --reload")


if __name__ == "__main__":
    main()
