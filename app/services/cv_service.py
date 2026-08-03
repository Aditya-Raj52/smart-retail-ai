"""
Module A — Computer Vision.

A1. cv_utils: reusable OpenCV preprocessing functions.
A2. ProductClassifier: image classification into 5 retail categories.
A3. FaceRecognizer: Haar cascade detection + LBPH recognition/encoding,
    used for "returning customer" loyalty detection.
"""
import os
from typing import Optional

import cv2
import joblib
import numpy as np
from skimage.feature import local_binary_pattern

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
ASSETS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")

# Newer opencv-python wheels no longer bundle the Haar cascade XML files, so we
# ship one under app/assets/ (sourced from the official OpenCV repo) and fall
# back to the package's own copy if present.
_bundled_cascade = os.path.join(ASSETS_DIR, "haarcascade_frontalface_default.xml")
_pkg_cascade = os.path.join(getattr(cv2.data, "haarcascades", ""), "haarcascade_frontalface_default.xml")
HAAR_CASCADE_PATH = _bundled_cascade if os.path.exists(_bundled_cascade) else _pkg_cascade


# ---------------------------------------------------------------------------
# A1. cv_utils — reusable preprocessing functions
# ---------------------------------------------------------------------------
def to_grayscale(img: np.ndarray) -> np.ndarray:
    if len(img.shape) == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def resize(img: np.ndarray, size=(128, 128)) -> np.ndarray:
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def blur(img: np.ndarray, k: int = 5) -> np.ndarray:
    return cv2.GaussianBlur(img, (k, k), 0)


def canny_edges(img: np.ndarray, t1: int = 100, t2: int = 200) -> np.ndarray:
    gray = to_grayscale(img)
    return cv2.Canny(gray, t1, t2)


def detect_faces(img: np.ndarray, cascade: Optional[cv2.CascadeClassifier] = None):
    """Returns list of (x, y, w, h) bounding boxes."""
    if cascade is None:
        cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
    gray = to_grayscale(img)
    boxes = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    return boxes


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes — unsupported or corrupt image file.")
    return img


# ---------------------------------------------------------------------------
# A2. Product classifier
# ---------------------------------------------------------------------------
class ProductClassifier:
    """
    Lightweight scikit-learn baseline (color histogram + LBP texture features
    -> RandomForest). See README section 5 for the MobileNetV2 upgrade path.
    """

    IMG_SIZE = (64, 64)

    def __init__(self, model_path: str = os.path.join(MODELS_DIR, "product_classifier.pkl")):
        self.model_path = model_path
        self.model = None
        self.classes_ = None
        if os.path.exists(model_path):
            self.load()

    @staticmethod
    def extract_features(img_bgr: np.ndarray) -> np.ndarray:
        img = resize(img_bgr, ProductClassifier.IMG_SIZE)
        gray = to_grayscale(img)

        # Color histogram (color is a strong signal for our synthetic categories)
        hist_b = cv2.calcHist([img], [0], None, [16], [0, 256]).flatten()
        hist_g = cv2.calcHist([img], [1], None, [16], [0, 256]).flatten()
        hist_r = cv2.calcHist([img], [2], None, [16], [0, 256]).flatten()

        # LBP texture histogram (captures the shape/edge patterns)
        lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
        lbp_hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10))

        features = np.concatenate([hist_b, hist_g, hist_r, lbp_hist]).astype(np.float32)
        norm = np.linalg.norm(features)
        return features / norm if norm > 0 else features

    def train(self, image_label_pairs):
        from sklearn.ensemble import RandomForestClassifier

        X = np.array([self.extract_features(img) for img, _ in image_label_pairs])
        y = np.array([label for _, label in image_label_pairs])

        clf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42)
        clf.fit(X, y)
        self.model = clf
        self.classes_ = clf.classes_.tolist()
        return clf

    def save(self):
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        joblib.dump({"model": self.model, "classes": self.classes_}, self.model_path)

    def load(self):
        payload = joblib.load(self.model_path)
        self.model = payload["model"]
        self.classes_ = payload["classes"]

    def predict(self, img_bgr: np.ndarray):
        if self.model is None:
            raise RuntimeError("ProductClassifier model not loaded/trained.")
        feats = self.extract_features(img_bgr).reshape(1, -1)
        probs = self.model.predict_proba(feats)[0]
        classes = self.model.classes_
        best_idx = int(np.argmax(probs))
        all_scores = {cls: float(p) for cls, p in zip(classes, probs)}
        return classes[best_idx], float(probs[best_idx]), all_scores


# ---------------------------------------------------------------------------
# A3. Face recognizer — Haar cascade detection + LBPH recognition
# ---------------------------------------------------------------------------
class FaceRecognizer:
    """
    Detect -> crop -> LBPH encode -> compare against enrolled customer faces.
    LBPH ("Local Binary Patterns Histograms") is used instead of dlib/
    face_recognition to keep the dependency footprint light and CPU-only.
    """

    FACE_SIZE = (200, 200)
    # LBPH prediction "confidence" is actually a distance: lower = better match.
    MATCH_THRESHOLD = 80.0

    def __init__(self, model_path: str = os.path.join(MODELS_DIR, "face_db.pkl")):
        self.model_path = model_path
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
        self.label_map = {}  # int label -> customer_id
        self._trained = False
        if os.path.exists(model_path):
            self.load()

    def _prep_face(self, gray_face: np.ndarray) -> np.ndarray:
        return cv2.resize(gray_face, self.FACE_SIZE)

    def enroll_from_images(self, customer_images: dict):
        """
        customer_images: {customer_id: [gray face crops as np.ndarray, ...]}
        """
        faces, labels = [], []
        label_map = {}
        for idx, (customer_id, imgs) in enumerate(customer_images.items()):
            label_map[idx] = customer_id
            for img in imgs:
                faces.append(self._prep_face(img))
                labels.append(idx)
        self.recognizer.train(faces, np.array(labels))
        self.label_map = label_map
        self._trained = True

    def save(self):
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        yml_path = self.model_path + ".yml"
        self.recognizer.write(yml_path)
        joblib.dump({"label_map": self.label_map, "yml_path": os.path.basename(yml_path)}, self.model_path)

    def load(self):
        payload = joblib.load(self.model_path)
        self.label_map = payload["label_map"]
        yml_path = os.path.join(os.path.dirname(self.model_path), payload["yml_path"])
        self.recognizer.read(yml_path)
        self._trained = True

    def detect_and_recognize(self, img_bgr: np.ndarray):
        """
        Returns (recognized: bool, customer_id: Optional[str], distance: float, message: str)
        """
        gray = to_grayscale(img_bgr)
        boxes = detect_faces(img_bgr, self.cascade)

        if len(boxes) == 0:
            return False, None, -1.0, "No face detected in the image."

        if not self._trained:
            return False, None, -1.0, "Face recognizer has no enrolled customers yet."

        # Use the largest detected face
        x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
        face_crop = self._prep_face(gray[y:y + h, x:x + w])

        label, distance = self.recognizer.predict(face_crop)
        customer_id = self.label_map.get(label)

        if distance <= self.MATCH_THRESHOLD:
            return True, customer_id, float(distance), f"Recognized returning customer {customer_id}."
        return False, None, float(distance), "Face detected but did not match any enrolled customer."
