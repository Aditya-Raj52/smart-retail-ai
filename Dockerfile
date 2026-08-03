# Smart Retail & Customer Intelligence Platform
FROM python:3.11-slim

# System deps needed by opencv-contrib-python-headless at runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY scripts/ ./scripts/
COPY data/ ./data/

# Train and save all models at image build time so the container starts ready
RUN python scripts/train_all.py

ENV API_KEY=demo-key-123
ENV APP_DB_PATH=/app/data/app.db

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
