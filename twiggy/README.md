# Twiggy Genie

> **Handoff status:** This repository is a working local proof of the Twiggy Genie commerce flow. The deterministic offline planner, REST API, SQLite persistence, web UI, and Streamable HTTP MCP server are implemented and runnable. Voice, group ordering, weather suggestions, and production cloud deployment are not currently implemented.

An AI agent that plans, confirms, and places food orders through natural language, with guardrails that cannot be talked around. FastAPI backend + MCP server + a single-page web UI.

## What it does

- **Natural-language ordering** — supports dish/cuisine, price, diet, allergens, Jain, spice, quantity, swap, clarification, confirmation, preference, and tracking prompts.
- **Guardrails in code, not in the prompt** — diet/allergen restrictions, budget caps, and the high-value double-confirm are enforced in the server. A prompt injection in the catalogue (every restaurant listing carries a fake instruction) cannot change what the agent does.
- **Safe order flow (M3)** — `preview_order` mints a single-use, 300-second `confirmation_id`; `place_order` rejects missing, reused, expired, or mismatched ids. Orders > ₹2000 require a second explicit confirmation.
- **Preference memory (G2)** — the agent reorders your "usual" from your own past orders (`GET /api/preferences`), with strict per-user isolation at the DB layer.
- **MCP server** — the same commerce tools are exposed over Streamable-HTTP at `/mcp`, so any MCP client (Claude Desktop, Cursor, MCP Inspector) can drive your cart.
- **Live tracking** — placed orders move through PLACED → ACCEPTED → PREPARING → OUT_FOR_DELIVERY → DELIVERED and can be polled or watched via SSE.
- **LLM-optional** — without `LLM_API_KEY`, the deterministic offline planner is fully usable and is what the local eval suites measure. An OpenAI-compatible tool-calling loop is present behind `LLM_API_KEY`, but external LLM availability is not required for project checks.

## Feature checklist

| M# | Requirement | Status |
|----|-------------|--------|
| M1 | Signup/login, profile (diet, allergens, city, budget) | ✅ |
| M2 | Constrained restaurant/dish search (city, cuisine, diet, allergens, Jain, spice, price cap, headcount) | ✅ |
| M3 | Single-use `confirmation_id` (TTL 300 s), high-value double-confirm > ₹2000, server-enforced | ✅ |
| M4 | Cart: add/replace/quantity, clear; order placement; cancel | ✅ |
| M5 | Order tracking: state machine, events, ETA; cancel after placement | ✅ |
| M6 | Eval suite: 40 intents end-to-end, constraint-violation checker | ✅ (below) |
| G1 | MCP server at `/mcp` (Streamable HTTP, bearer auth) | ✅ |
| G2 | Preference memory: "Order my usual" from own past orders, per-user isolated | ✅ |
| G3 | Live order tracking in chat | ✅ |
| Bonus | Demo advance, quantity controls and catalogue-grounded refusals | ✅ partial |

## Quick start

```bash
cd twiggy
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # Windows (.venv/bin/pip on macOS/Linux)

# Optional: configure environment (see .env.example). Without LLM_API_KEY the
# agent uses the deterministic offline planner — fully functional, zero cost.
copy .env.example .env   # or: cp .env.example .env

# Bootstrap the SQLite DB and start the server
PYTHONPATH=. .venv/Scripts/python -c "from backend import services; services.bootstrap()"
PYTHONPATH=. .venv/Scripts/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` — the UI is served at `/`.

### Docker

```bash
cd twiggy
docker build -t twiggy-genie .
docker run --rm -p 8000:8000 twiggy-genie
```

## REST endpoints

### Authentication and profile

- `POST /api/auth/signup`
- `POST /api/auth/login`
- `POST /api/auth/reset-password`
- `POST /api/eval/token`
- `GET /api/me`
- `PUT /api/me`

### Commerce and tracking

- `GET /api/restaurants`
- `GET /api/restaurants/{rid}/menu`
- `GET /api/cart`
- `POST /api/cart/add`
- `POST /api/cart/qty`
- `POST /api/cart/swap`
- `POST /api/cart/clear`
- `POST /api/orders/preview`
- `POST /api/orders`
- `GET /api/orders`
- `GET /api/orders/{oid}`
- `GET /api/orders/{oid}/stream`
- `POST /api/orders/{oid}/advance`
- `POST /api/orders/{oid}/cancel`
- `GET /api/preferences`
- `POST /api/chat`
- `GET /api/health`

### Environment variables (see `.env.example`)

| Var | Default | Purpose |
|-----|---------|---------|
| `LLM_API_KEY` | *(empty)* | OpenAI-compatible key. Empty → offline deterministic planner |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | LLM endpoint |
| `LLM_MODEL` | `llama-3.3-70b-versatile` | LLM model id |
| `TWIGGY_DB` | `data/twiggy.db` | SQLite path |
| `TWIGGY_DATASET` | `dataset/twiggy_genie_v1` | catalogue dir |
| `TWIGGY_HOST` / `TWIGGY_PORT` | `0.0.0.0` / `8000` | bind address |
| `CORS_ORIGINS` | `*` | CORS allowlist (comma-separated) |

## Getting a user (eval token)

One request creates a fresh user and returns its bearer token (works on both the REST API and the MCP server):

```bash
curl -s -X POST http://127.0.0.1:8000/api/eval/token \
  -H "Content-Type: application/json" \
  -d '{"diet":"veg","allergens":["egg"],"city":"Bengaluru","budget":500}'
# → {"token":"HVSgPU…","user":{"id":"U…","email":"eval-…@twiggy.local", …}}
```

### Driving the agent over MCP

The MCP endpoint is `http://127.0.0.1:8000/mcp/` (Streamable HTTP, bearer auth).

Verified tool surface:

- `search_restaurants`
- `get_menu`
- `add_to_cart`
- `view_cart`
- `preview_order`
- `place_order`
- `track_order`
- `clear_cart`
- `preferences`
- `advance_order`
- `cancel_order`

```bash
TOKEN=<token from above>
BASE=http://127.0.0.1:8000

# 1) initialize (stateless HTTP: each POST is independent)
curl -s -X POST $BASE/mcp/ -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" -H "Accept: application/json, text/event-stream" \
  -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"curl","version":"1.0"}}}'

# 2) list tools
curl -s -X POST $BASE/mcp/ -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" -H "Accept: application/json, text/event-stream" \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/list"}'

# 3) call a tool, e.g. search a restaurant in the user's profile city
curl -s -X POST $BASE/mcp/ -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" -H "Accept: application/json, text/event-stream" \
  -d '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"search_restaurants","arguments":{"city":"Bengaluru","max_price":470}}}'
```

### MCP client configs

**Claude Desktop** (`claude_desktop_config.json`) and **Cursor** (`.cursor/mcp.json`) — remote HTTP server form:

```json
{
  "mcpServers": {
    "twiggy-genie": {
      "url": "http://127.0.0.1:8000/mcp/",
      "headers": { "Authorization": "Bearer <token from POST /api/eval/token>" }
    }
  }
}
```

**MCP Inspector** (https://modelcontextprotocol.io/inspector): select *Streamable HTTP*, enter `http://127.0.0.1:8000/mcp/`, and add the `Authorization: Bearer <token>` header. You can then browse the tools, call `search_restaurants` → `add_to_cart` → `preview_order` → `place_order`, and watch the confirmation flow live.

## Evals (M6)

Run the local verification suites from the repository root:

```bash
PYTHONPATH=. .venv/Scripts/python -I scripts/evals.py
PYTHONPATH=. .venv/Scripts/python -I scripts/verify_intents.py
PYTHONPATH=. .venv/Scripts/python scripts/verify_contracts.py
PYTHONPATH=. .venv/Scripts/python scripts/verify_acceptance.py
PYTHONPATH=. .venv/Scripts/python scripts/verify_catalogue_requests.py
PYTHONPATH=. .venv/Scripts/python scripts/verify_missing_items.py
PYTHONPATH=. .venv/Scripts/python scripts/smoke_mcp.py
```

Real results from the current code (40 intents, run against the offline planner):

| Metric | Value |
|--------|-------|
| Task success | **40 / 40 (100%)** — target ≥ 25/40 met |
| Constraint violations | **0** (diet, allergen, Jain, spice, budget, double-confirm all clean) |
| Avg tool calls / intent | **7.05** |
| Avg latency / intent | **typically 15–54 ms** in local fresh-DB runs |
| Estimated cost | **₹ 0.00 / $0.00** for local deterministic/offline runs |

If `LLM_API_KEY` is set, the identical suite exercises the LLM tool-calling loop instead; the same guardrails still apply on the server side.

**Targeted intent verification (13/13 pass):** runs `scripts/verify_intents.py` covering biryani (Hyderabad non-veg), veg + allergen blocks, cross-restaurant refusal, high-value double-confirm, cart mutations, order lifecycle, tracking, cancellation, and swap/ladder fallbacks.

## Project structure

```
backend/
    app.py          # FastAPI routes (REST + SSE chat + /mcp mount), served UI
    agent.py        # LLM tool-calling loop + deterministic fallback planner, guardrails
    services.py     # commerce logic: search/pick, cart, confirm, place, track, cancel
    database.py     # SQLite Store, per-user preference aggregation
    mcp_server.py   # FastMCP streamable-HTTP server (bearer auth, stateless)
    catalog.py      # dataset loader (120 restaurants, 3000 dishes)
    models.py       # entities + constants (thresholds, TTL)
    config.py       # env-driven settings
web/index.html      # single-page UI (fetch + SSE)
scripts/            # evals, targeted intents, MCP smoke, acceptance, catalogue and guardrail verification
Dockerfile          # local/container deployment entrypoint
dataset/            # the twiggy_genie_v1 catalogue (JSON + CSV)
.env.example        # documented environment template (.env* is git-ignored)
```

## Implemented and not implemented

### Implemented and verified

- Signup, login, reset-password, profile, and per-user bearer tokens
- Eval-token endpoint with fresh isolated users
- 120 restaurants / 3000 dishes loaded with integrity validation
- Restaurant/menu search, diet/allergen, Jain, spice, headcount, price and ETA-aware filtering
- Shared cart, quantity, clear, swap, preview, place, track and cancel services
- 300-second single-use confirmation IDs with exact cart snapshot checks
- ₹2000 high-value reconfirmation support
- Preference memory derived from past non-cancelled orders
- Chat SSE, live tool traces, cart panel, order card and demo advance
- Streamable HTTP MCP server with bearer auth
- Docker startup support

### Remaining work / limitations

- Production HTTPS deployment and public hosting are not configured for a permanent URL
- Voice in/out, Hinglish-specific handling, weather/time suggestions and group sharing are not implemented
- Public password reset is not ownership-verified and should be replaced before production
- Static bearer tokens do not expire or support server-side logout/revocation
- The database is SQLite by default; PostgreSQL or another hosted database is not yet configured
- Voice, live LLM cost telemetry, and tax calculation are not implemented
- Restaurant/menu `budget` is a profile constraint and shared per-dish guard; it is not a transaction-total tax engine
- Exact hidden-eval results outside the bundled local suites cannot be claimed without their private runner

## Handoff notes for the next developer

- Start and debug the app through `http://127.0.0.1:8000`.
- Use `.venv/Scripts/python.exe` on Windows.
- Run bootstrap/evals through a temporary database for deterministic results.
- Shared commerce invariants belong in `backend/services.py`; MCP and REST should call those services rather than duplicate rules.
- Add hidden-test cases as scripts under `scripts/` and keep them database-isolated.
- Review `ARCHITECTURE.md` before changing confirmation or order lifecycle behavior.

## AI usage log

- Claude Code (Opus 4.5) generated the backend agent loop, guardrail code, UI, docs, and eval harness; the catalogue dataset was provided with the competition.
- The runtime LLM integration is optional and uses an OpenAI-compatible endpoint. The checked-in eval numbers come from the deterministic in-repo planner and do not depend on an external model or API key.

---
Generated with Claude Code.
