"""
Generates synthetic-but-realistic training data so the whole project is
runnable offline with no external dataset downloads:

1. data/reviews.csv       -> ~300 labeled review sentences (positive/negative/neutral)
2. data/products/<class>/ -> synthetic product images for 5 categories
3. data/faces/<customer>/ -> synthetic per-customer "face-like" textured images

Replace these with real datasets (see README section 7) for a real submission.
"""
import csv
import os
import random

import numpy as np
from PIL import Image, ImageDraw

random.seed(42)
np.random.seed(42)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")


# ---------------------------------------------------------------------------
# 1. Sentiment / review dataset
# ---------------------------------------------------------------------------
PRODUCTS = ["shoes", "handbag", "phone case", "jacket", "blender", "headphones",
            "dress", "backpack", "watch", "sneakers", "laptop stand", "sunglasses"]

POSITIVE_TEMPLATES = [
    "These {p} exceeded my expectations, great quality for the price.",
    "I absolutely love my new {p}, will definitely buy again.",
    "Fast shipping and the {p} looks even better in person.",
    "Excellent {p}, super comfortable and well made.",
    "Best {p} I've purchased this year, highly recommend.",
    "The {p} arrived on time and works perfectly.",
    "Great customer service and the {p} is fantastic.",
    "Five stars, the {p} is exactly as described and very durable.",
    "My {p} is amazing, worth every penny.",
    "Impressed with the build quality of this {p}.",
]
NEGATIVE_TEMPLATES = [
    "The {p} broke after just two days, very disappointed.",
    "Terrible quality, my {p} arrived damaged.",
    "I regret buying this {p}, it was a waste of money.",
    "The {p} does not match the pictures at all, poor quality.",
    "Customer service was unhelpful when my {p} stopped working.",
    "Very cheaply made {p}, would not recommend to anyone.",
    "The {p} stopped working within a week, awful experience.",
    "Extremely disappointed with this {p}, requesting a refund.",
    "The {p} was the wrong size and returns were a hassle.",
    "Worst {p} I have ever bought, do not waste your money.",
]
NEUTRAL_TEMPLATES = [
    "The {p} is okay, nothing special but does the job.",
    "Average {p}, works as expected but not impressive.",
    "The {p} arrived a bit later than the estimated delivery date.",
    "It's a decent {p} for the price, could be better.",
    "The {p} is fine, matches the description reasonably well.",
    "Not bad, not great — the {p} is just average overall.",
    "The {p} works fine so far, will update after more use.",
    "A standard {p}, does what it says without any surprises.",
]

def build_reviews_csv(path, n_per_class=100):
    rows = []
    for templates, label in [(POSITIVE_TEMPLATES, "positive"),
                              (NEGATIVE_TEMPLATES, "negative"),
                              (NEUTRAL_TEMPLATES, "neutral")]:
        for _ in range(n_per_class):
            t = random.choice(templates)
            p = random.choice(PRODUCTS)
            rows.append({"review": t.format(p=p), "sentiment": label})
    random.shuffle(rows)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["review", "sentiment"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} reviews to {path}")


# ---------------------------------------------------------------------------
# 2. Synthetic product images (5 categories, distinguishable by shape+color)
# ---------------------------------------------------------------------------
PRODUCT_CLASSES = {
    "shoes": {"color": (139, 69, 19), "shape": "ellipse_wide"},
    "bags": {"color": (30, 90, 200), "shape": "rectangle"},
    "electronics": {"color": (50, 50, 50), "shape": "square_grid"},
    "clothing": {"color": (200, 30, 100), "shape": "triangle"},
    "groceries": {"color": (40, 160, 60), "shape": "circle"},
}

def _draw_shape(draw, shape, color, size, jitter):
    w, h = size
    cx, cy = w // 2 + jitter, h // 2 + jitter
    if shape == "ellipse_wide":
        draw.ellipse([cx - w // 3, cy - h // 6, cx + w // 3, cy + h // 6], fill=color)
    elif shape == "rectangle":
        draw.rectangle([cx - w // 4, cy - h // 3, cx + w // 4, cy + h // 3], fill=color)
    elif shape == "square_grid":
        s = w // 5
        for i in range(-1, 2):
            for j in range(-1, 2):
                draw.rectangle([cx + i * s - s // 3, cy + j * s - s // 3,
                                 cx + i * s + s // 3, cy + j * s + s // 3], fill=color)
    elif shape == "triangle":
        draw.polygon([(cx, cy - h // 3), (cx - w // 3, cy + h // 3), (cx + w // 3, cy + h // 3)], fill=color)
    elif shape == "circle":
        r = min(w, h) // 3
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)

def build_product_images(root, img_size=64, n_per_class=60):
    os.makedirs(root, exist_ok=True)
    for cls, cfg in PRODUCT_CLASSES.items():
        cls_dir = os.path.join(root, cls)
        os.makedirs(cls_dir, exist_ok=True)
        for i in range(n_per_class):
            img = Image.new("RGB", (img_size, img_size),
                             color=tuple(np.random.randint(200, 255, size=3)))
            draw = ImageDraw.Draw(img)
            jitter = random.randint(-6, 6)
            color = tuple(int(max(0, min(255, c + random.randint(-20, 20)))) for c in cfg["color"])
            _draw_shape(draw, cfg["shape"], color, (img_size, img_size), jitter)
            # add noise
            arr = np.array(img).astype(np.int16)
            noise = np.random.randint(-10, 10, arr.shape)
            arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
            Image.fromarray(arr).save(os.path.join(cls_dir, f"{cls}_{i:03d}.png"))
    print(f"Wrote synthetic product images to {root}")


# ---------------------------------------------------------------------------
# 3. Synthetic per-customer face-like images (for LBPH enrollment demo)
# ---------------------------------------------------------------------------
DEMO_CUSTOMERS = ["cust_alice", "cust_bob", "cust_carla", "cust_derek"]

def build_face_images(root, img_size=200, n_per_customer=15):
    os.makedirs(root, exist_ok=True)
    for idx, cust in enumerate(DEMO_CUSTOMERS):
        cust_dir = os.path.join(root, cust)
        os.makedirs(cust_dir, exist_ok=True)
        base_tone = 90 + idx * 25
        for i in range(n_per_customer):
            img = np.full((img_size, img_size), base_tone, dtype=np.uint8)
            rng = np.random.default_rng(idx * 100 + i)
            # distinct per-customer texture pattern (stand-in for real face features)
            yy, xx = np.mgrid[0:img_size, 0:img_size]
            pattern = (np.sin(xx / (8 + idx * 3)) * 20 + np.cos(yy / (10 + idx * 2)) * 20)
            img = np.clip(img + pattern + rng.integers(-8, 8, size=img.shape), 0, 255).astype(np.uint8)
            # simple face-ish oval so Haar cascade can be swapped for a real detector later
            Image.fromarray(img).save(os.path.join(cust_dir, f"{cust}_{i:02d}.png"))
    print(f"Wrote synthetic face textures to {root}")


if __name__ == "__main__":
    build_reviews_csv(os.path.join(DATA_DIR, "reviews.csv"))
    build_product_images(os.path.join(DATA_DIR, "products"))
    build_face_images(os.path.join(DATA_DIR, "faces"))
