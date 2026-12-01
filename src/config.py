"""
Shared settings for every script, read from the .env file in the project folder.

Copy .env.example to .env and fill in your values. The .env file is listed in
.gitignore, so your keys are never uploaded to GitHub.
"""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load .env from the project folder (one level above src/)
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


def _required(name):
    value = os.getenv(name, "").strip()
    if not value or value.startswith("your_"):
        sys.exit(f"Missing setting {name} - add it to your .env file (see .env.example).")
    return value


# --- Elasticsearch
ES_URL = os.getenv("ES_URL", "http://localhost:9200")
ES_API_KEY = _required("ES_API_KEY")
INDEX_NAME = os.getenv("INDEX_NAME", "sebi-circulars")

# --- LLM (any OpenAI-compatible API). Only needed by 5_ask.py.
LLM_BASE_URL = os.getenv("LLM_BASE_URL") or None
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
