"""Runtime configuration. Everything is overridable via environment so the
same code runs locally and on a hosted link."""
import os
from pathlib import Path
from urllib.parse import urlsplit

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

def resolve_mcp_issuer_url(environ: dict[str, str] | None = None) -> str:
    """Pick the public host FastMCP should accept for protected requests.

    An explicit project value wins. On Vercel, use its stable production
    domain (falling back to the deployment URL for previews). Local runs keep
    the localhost default.
    """
    env = os.environ if environ is None else environ
    configured = env.get("MCP_ISSUER_URL", "").strip().rstrip("/")
    if configured:
        return configured

    host = (env.get("VERCEL_PROJECT_PRODUCTION_URL") or env.get("VERCEL_URL") or "").strip().strip("/")
    if host:
        if "://" not in host:
            host = f"https://{host}"
        return host.rstrip("/")

    return "http://127.0.0.1:8000"


def resolve_mcp_allowed_hosts(environ: dict[str, str] | None = None) -> list[str]:
    """Return exact MCP Host headers for local and Vercel request domains.

    Vercel can forward requests to a deployment-specific hostname while the
    public issuer remains the stable project domain, so both are allowed.
    """
    env = os.environ if environ is None else environ
    hosts = {"127.0.0.1:*", "localhost:*", "[::1]:*"}
    for key in ("MCP_ISSUER_URL", "VERCEL_PROJECT_PRODUCTION_URL", "VERCEL_URL"):
        value = env.get(key, "").strip().rstrip("/")
        if not value:
            continue
        parsed = urlsplit(value if "://" in value else f"https://{value}")
        if parsed.netloc:
            hosts.add(parsed.netloc.lower())
    return sorted(hosts)


def resolve_mcp_allowed_origins(environ: dict[str, str] | None = None) -> list[str]:
    """Match browser origins to the same public domains accepted as Hosts."""
    env = os.environ if environ is None else environ
    origins = {"http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"}
    for key in ("MCP_ISSUER_URL", "VERCEL_PROJECT_PRODUCTION_URL", "VERCEL_URL"):
        value = env.get(key, "").strip().rstrip("/")
        if not value:
            continue
        parsed = urlsplit(value if "://" in value else f"https://{value}")
        if parsed.netloc:
            origins.add(f"{parsed.scheme.lower()}://{parsed.netloc.lower()}")
    return sorted(origins)


# FastMCP validates the Host header against this origin. The Vercel system
# variables are available in production at runtime, so the hosted endpoint
# accepts its stable production domain without a manual per-deployment value.
MCP_ISSUER_URL = resolve_mcp_issuer_url()

# CORS for the Genie web app
CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "*")
