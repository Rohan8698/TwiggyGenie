"""Runtime configuration. Everything is overridable via environment so the
same code runs locally and on a hosted link."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

DATABASE_URL = os.environ.get("DATABASE_URL", "").strip()
DB_PATH = os.environ.get("TWIGGY_DB", str(DATA_DIR / "twiggy.db"))
if not DATABASE_URL:
    DATA_DIR.mkdir(exist_ok=True)

# Dataset location: repo-bundled copy by default, overridable for testing.
DATASET_DIR = os.environ.get("TWIGGY_DATASET", str(ROOT / "dataset" / "twiggy_genie_v1"))

HOST = os.environ.get("TWIGGY_HOST", "0.0.0.0")
PORT = int(os.environ.get("TWIGGY_PORT", "8000"))

# Genie agent LLM. OpenAI-compatible endpoint: works with Groq, OpenRouter,
# OpenAI, or any local server (vLLM/Ollama). GEMINI/Groq keys are common.
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile")

# Public base URL advertised by MCP auth metadata. Set this to the deployed
# origin when the service is not running locally.
MCP_ISSUER_URL = os.environ.get("MCP_ISSUER_URL", "http://127.0.0.1:8000").rstrip("/")

# CORS for the Genie web app
CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "*")
