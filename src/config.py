"""Central settings. Secrets come from .env (never hard-code keys)."""
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
VECTOR_DIR = BASE_DIR / "vector_db"
COLLECTION = "hotel_kb"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 5
# If even the best chunk is farther than this (cosine distance), the question is clearly unrelated
# and the LLM call is skipped. Calibrated with evaluation/check_distances.py: the highest on-topic
# question is 0.86, clearly unrelated ones are 0.95. Borderline questions still go to the LLM, whose
# grounded prompt answers "not available". Tune via .env if needed.
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", "0.92"))

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

HOTELS = ["chennai", "bangalore", "mumbai"]

# Conversation memory: how many recent messages (user + assistant) are used to resolve follow-ups.
MAX_HISTORY_MESSAGES = 6
