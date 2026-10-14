import nbformat as nbf


def make_notebook(cells, path):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    with open(path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print("wrote", path)


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


# ---------------------------------------------------------------------------
# Notebook 1: Image classifier training
# ---------------------------------------------------------------------------
nb1_cells = [
    md("# 01 — Product Image Classifier Training\n\n"
       "Trains the 5-class product image classifier used by `POST /classify-product`.\n\n"
       "**Approach:** color-histogram + LBP texture features -> `RandomForestClassifier` "
       "(scikit-learn). This keeps the notebook runnable with no GPU and no external "
       "dataset download. See the README for the MobileNetV2/TensorFlow transfer-learning "
       "upgrade path once you plug in a real labeled dataset (Fashion-MNIST or the Kaggle "
       "'Retail Product Checkout Dataset')."),
    code("import os, sys\n"
         "sys.path.insert(0, os.path.abspath('..'))\n"
         "\n"
         "import cv2\n"
         "import numpy as np\n"
         "import matplotlib.pyplot as plt\n"
         "\n"
         "from scripts.generate_synthetic_data import build_product_images, PRODUCT_CLASSES\n"
         "from app.services.cv_service import ProductClassifier"),
    md("## 1. Generate / load the synthetic product dataset\n\n"
       "Replace this cell with real dataset loading code (e.g. reading Fashion-MNIST or a "
       "folder of labeled product photos) for a real submission."),
    code("DATA_DIR = os.path.abspath('../data/products')\n"
         "build_product_images(DATA_DIR, n_per_class=60)\n"
         "print('classes:', list(PRODUCT_CLASSES.keys()))"),
    md("## 2. Preview a few samples per class"),
    code("fig, axes = plt.subplots(1, 5, figsize=(15, 3))\n"
         "for ax, cls in zip(axes, PRODUCT_CLASSES.keys()):\n"
         "    sample_path = os.path.join(DATA_DIR, cls, os.listdir(os.path.join(DATA_DIR, cls))[0])\n"
         "    img = cv2.cvtColor(cv2.imread(sample_path), cv2.COLOR_BGR2RGB)\n"
         "    ax.imshow(img)\n"
         "    ax.set_title(cls)\n"
         "    ax.axis('off')\n"
         "plt.tight_layout()\n"
         "plt.show()"),
    md("## 3. Load all images + labels"),
    code("pairs = []\n"
         "for cls in sorted(os.listdir(DATA_DIR)):\n"
         "    cls_dir = os.path.join(DATA_DIR, cls)\n"
         "    if not os.path.isdir(cls_dir):\n"
         "        continue\n"
         "    for fname in os.listdir(cls_dir):\n"
         "        img = cv2.imread(os.path.join(cls_dir, fname))\n"
         "        if img is not None:\n"
         "            pairs.append((img, cls))\n"
         "print(f'Loaded {len(pairs)} images')"),
    md("## 4. Train/test split + train the classifier"),
    code("from sklearn.model_selection import train_test_split\n"
         "\n"
         "train_pairs, test_pairs = train_test_split(pairs, test_size=0.2, random_state=42,\n"
         "                                            stratify=[l for _, l in pairs])\n"
         "\n"
         "clf = ProductClassifier()\n"
         "clf.train(train_pairs)\n"
         "print('Trained on', len(train_pairs), 'images')"),
    md("## 5. Evaluate on the held-out test split"),
    code("from sklearn.metrics import classification_report\n"
         "\n"
         "y_true = [label for _, label in test_pairs]\n"
         "y_pred = [clf.predict(img)[0] for img, _ in test_pairs]\n"
         "print(classification_report(y_true, y_pred))"),
    md("## 6. Save the model artifact used by the API"),
    code("clf.save()\n"
         "print('Saved ->', clf.model_path)"),
    md("## 7. Try a single prediction"),
    code("sample_img, sample_label = test_pairs[0]\n"
         "pred, conf, scores = clf.predict(sample_img)\n"
         "print(f'true={sample_label}  predicted={pred}  confidence={conf:.2f}')\n"
         "print('all_scores:', scores)"),
]

# ---------------------------------------------------------------------------
# Notebook 2: Face recognition setup
# ---------------------------------------------------------------------------
nb2_cells = [
    md("# 02 — Face Recognition Setup (Returning-Customer Detection)\n\n"
       "Builds the enrollment pipeline behind `POST /recognize-face`: Haar cascade "
       "**detection** + LBPH **recognition/encoding**.\n\n"
       "### ⚠️ Ethics note (read before running with real faces)\n"
       "- Only enroll images from people who have given **explicit consent**.\n"
       "- Face encodings are biometric data — store them securely and support deletion requests.\n"
       "- LBPH/Haar-cascade accuracy varies across skin tone, age, and lighting — audit for bias "
       "before any real deployment, and always offer a non-biometric checkout alternative.\n\n"
       "This notebook enrolls **synthetic** per-customer textures by default (no real biometric "
       "data), which is enough to demonstrate the enrollment → save → load → match pipeline "
       "mechanically. Swap in a real (consenting) photo dataset, e.g. an LFW subset, to see "
       "actual face-recognition behavior end-to-end."),
    code("import os, sys\n"
         "sys.path.insert(0, os.path.abspath('..'))\n"
         "\n"
         "import cv2\n"
         "import matplotlib.pyplot as plt\n"
         "\n"
         "from scripts.generate_synthetic_data import build_face_images, DEMO_CUSTOMERS\n"
         "from app.services.cv_service import FaceRecognizer, detect_faces, HAAR_CASCADE_PATH"),
    md("## 1. Generate / load per-customer enrollment images"),
    code("FACES_DIR = os.path.abspath('../data/faces')\n"
         "build_face_images(FACES_DIR, n_per_customer=15)\n"
         "print('Enrolled customers:', DEMO_CUSTOMERS)"),
    md("## 2. Preview enrollment images"),
    code("fig, axes = plt.subplots(1, 4, figsize=(12, 3))\n"
         "for ax, cust in zip(axes, DEMO_CUSTOMERS):\n"
         "    sample = os.path.join(FACES_DIR, cust, os.listdir(os.path.join(FACES_DIR, cust))[0])\n"
         "    img = cv2.imread(sample, cv2.IMREAD_GRAYSCALE)\n"
         "    ax.imshow(img, cmap='gray')\n"
         "    ax.set_title(cust)\n"
         "    ax.axis('off')\n"
         "plt.tight_layout()\n"
         "plt.show()"),
    md("## 3. Load images per customer and train the LBPH recognizer"),
    code("customer_images = {}\n"
         "for cust in DEMO_CUSTOMERS:\n"
         "    cust_dir = os.path.join(FACES_DIR, cust)\n"
         "    imgs = [cv2.imread(os.path.join(cust_dir, f), cv2.IMREAD_GRAYSCALE)\n"
         "            for f in sorted(os.listdir(cust_dir))]\n"
         "    customer_images[cust] = [im for im in imgs if im is not None]\n"
         "    print(cust, '->', len(customer_images[cust]), 'images')\n"
         "\n"
         "fr = FaceRecognizer()\n"
         "fr.enroll_from_images(customer_images)\n"
         "print('Label map:', fr.label_map)"),
    md("## 4. Save the enrolled model used by the API"),
    code("fr.save()\n"
         "print('Saved ->', fr.model_path)"),
    md("## 5. Test detection on a held-out enrollment image\n\n"
       "With synthetic textures, Haar cascade correctly reports **no face detected** — that's "
       "expected and demonstrates the detection stage works as intended (it doesn't hallucinate "
       "faces where there are none). Load a real photo below to see a full match."),
    code("test_cust = DEMO_CUSTOMERS[0]\n"
         "test_dir = os.path.join(FACES_DIR, test_cust)\n"
         "test_img_path = os.path.join(test_dir, os.listdir(test_dir)[-1])\n"
         "test_img = cv2.imread(test_img_path)\n"
         "\n"
         "recognized, customer_id, distance, message = fr.detect_and_recognize(test_img)\n"
         "print(recognized, customer_id, distance, message)"),
    md("## 6. (Optional) Try with a real photo\n\n"
       "Uncomment and point this at a real, consenting photo to see full detection + matching."),
    code("# real_img = cv2.imread('/path/to/real_photo.jpg')\n"
         "# recognized, customer_id, distance, message = fr.detect_and_recognize(real_img)\n"
         "# print(recognized, customer_id, distance, message)"),
]

# ---------------------------------------------------------------------------
# Notebook 3: Sentiment model training
# ---------------------------------------------------------------------------
nb3_cells = [
    md("# 03 — Sentiment Model Training\n\n"
       "Trains the review/chat sentiment classifier used by `POST /analyze-sentiment`: "
       "text preprocessing (B1) + TF-IDF + Logistic Regression (B2 baseline).\n\n"
       "Swap `data/reviews.csv` for a real labeled dataset (e.g. Kaggle 'Women's "
       "E-Commerce Clothing Reviews') for a real submission — the training code below "
       "doesn't change."),
    code("import os, sys\n"
         "sys.path.insert(0, os.path.abspath('..'))\n"
         "\n"
         "import csv\n"
         "import pandas as pd\n"
         "\n"
         "from scripts.generate_synthetic_data import build_reviews_csv\n"
         "from app.services.nlp_service import SentimentAnalyzer, preprocess_text"),
    md("## 1. Generate / load the reviews dataset"),
    code("REVIEWS_CSV = os.path.abspath('../data/reviews.csv')\n"
         "build_reviews_csv(REVIEWS_CSV, n_per_class=100)\n"
         "\n"
         "df = pd.read_csv(REVIEWS_CSV)\n"
         "df.head()"),
    md("## 2. Class balance"),
    code("df['sentiment'].value_counts()"),
    md("## 3. Preview text preprocessing (B1)"),
    code("sample = df['review'].iloc[0]\n"
         "print('before:', sample)\n"
         "print('after: ', preprocess_text(sample))"),
    md("## 4. Train/test split + train TF-IDF + Logistic Regression (B2)"),
    code("from sklearn.model_selection import train_test_split\n"
         "\n"
         "train_df, test_df = train_test_split(df, test_size=0.2, random_state=42,\n"
         "                                      stratify=df['sentiment'])\n"
         "\n"
         "sa = SentimentAnalyzer()\n"
         "sa.train(train_df['review'].tolist(), train_df['sentiment'].tolist())\n"
         "print('Trained on', len(train_df), 'reviews')"),
    md("## 5. Evaluate on the held-out test split"),
    code("from sklearn.metrics import classification_report, confusion_matrix\n"
         "\n"
         "y_true = test_df['sentiment'].tolist()\n"
         "y_pred = [sa.predict(t)[0] for t in test_df['review']]\n"
         "print(classification_report(y_true, y_pred))\n"
         "print(confusion_matrix(y_true, y_pred, labels=['positive', 'neutral', 'negative']))"),
    md("## 6. Save the model artifacts used by the API"),
    code("sa.save()\n"
         "print('Saved ->', sa.model_path, 'and', sa.vectorizer_path)"),
    md("## 7. Try a few custom sentences"),
    code("for text in [\n"
         "    'This is the best purchase I have made all year!',\n"
         "    'Completely broken on arrival, do not buy.',\n"
         "    'It is okay, nothing special.',\n"
         "]:\n"
         "    label, conf, scores = sa.predict(text)\n"
         "    print(f'{label:8s} ({conf:.2f})  <- {text}')"),
    md("## 8. Stretch goal: fine-tune DistilBERT\n\n"
       "For higher accuracy than the TF-IDF baseline, fine-tune a small transformer via "
       "HuggingFace `transformers` on the same `reviews.csv` (or a larger real dataset). "
       "This requires `pip install transformers torch` and, ideally, a GPU — left as an "
       "extension rather than a default dependency to keep this project lightweight and "
       "CPU-runnable out of the box."),
]

import os as _os

NOTEBOOKS_DIR = "notebooks"
_os.makedirs(NOTEBOOKS_DIR, exist_ok=True)

make_notebook(nb1_cells, _os.path.join(NOTEBOOKS_DIR, "01_image_classifier_training.ipynb"))
make_notebook(nb2_cells, _os.path.join(NOTEBOOKS_DIR, "02_face_recognition_setup.ipynb"))
make_notebook(nb3_cells, _os.path.join(NOTEBOOKS_DIR, "03_sentiment_model_training.ipynb"))
