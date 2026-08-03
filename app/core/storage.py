"""
Lightweight SQLite persistence layer for the platform's three log tables:
customer_visits, reviews, chat_logs. Kept dependency-free (stdlib sqlite3)
to match the project's "storage" deliverable without pulling in a full ORM.
"""
import os
import sqlite3
import time
from contextlib import contextmanager
from typing import Optional

DB_PATH = os.environ.get("APP_DB_PATH", os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "..", "data", "app.db"
))
DB_PATH = os.path.abspath(DB_PATH)


def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS customer_visits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_id TEXT,
                recognized INTEGER,
                confidence REAL,
                timestamp REAL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT,
                sentiment TEXT,
                confidence REAL,
                timestamp REAL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                customer_id TEXT,
                message TEXT,
                matched_intent TEXT,
                confidence REAL,
                method TEXT,
                timestamp REAL
            )
        """)
        conn.commit()


@contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH)
    try:
        yield conn
    finally:
        conn.close()


def log_visit(customer_id: Optional[str], recognized: bool, confidence: float):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO customer_visits (customer_id, recognized, confidence, timestamp) VALUES (?, ?, ?, ?)",
            (customer_id, int(recognized), confidence, time.time()),
        )
        conn.commit()


def log_review(text: str, sentiment: str, confidence: float):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO reviews (text, sentiment, confidence, timestamp) VALUES (?, ?, ?, ?)",
            (text, sentiment, confidence, time.time()),
        )
        conn.commit()


def log_chat(customer_id: Optional[str], message: str, matched_intent: str, confidence: float, method: str):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO chat_logs (customer_id, message, matched_intent, confidence, method, timestamp) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (customer_id, message, matched_intent, confidence, method, time.time()),
        )
        conn.commit()


def get_stats() -> dict:
    with get_conn() as conn:
        cur = conn.cursor()

        cur.execute("SELECT COUNT(*) FROM customer_visits")
        total_visits = cur.fetchone()[0]

        cur.execute("SELECT COUNT(DISTINCT customer_id) FROM customer_visits WHERE recognized = 1")
        unique_customers = cur.fetchone()[0]

        cur.execute("SELECT COUNT(*) FROM reviews")
        total_reviews = cur.fetchone()[0]

        cur.execute("SELECT sentiment, COUNT(*) FROM reviews GROUP BY sentiment")
        sentiment_breakdown = {row[0]: row[1] for row in cur.fetchall()}

        cur.execute("SELECT COUNT(*) FROM chat_logs")
        total_chats = cur.fetchone()[0]

        cur.execute(
            "SELECT matched_intent, COUNT(*) as c FROM chat_logs GROUP BY matched_intent ORDER BY c DESC LIMIT 5"
        )
        top_intents = {row[0]: row[1] for row in cur.fetchall()}

    return {
        "total_visits": total_visits,
        "unique_customers_recognized": unique_customers,
        "total_reviews_analyzed": total_reviews,
        "sentiment_breakdown": sentiment_breakdown,
        "total_chat_messages": total_chats,
        "top_intents": top_intents,
    }
