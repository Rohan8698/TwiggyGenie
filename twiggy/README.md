# Twiggy Genie

> **Live status (2026-12-26):** Deployed at [twiggy-one-pi.vercel.app](https://twiggy-one-pi.vercel.app/). Production health and authenticated Streamable HTTP MCP were tested with the official Python SDK, including search, menu, cart, preview, confirmation rejection, placement, tracking, and cancellation on a test user. The 40-intent local evaluation passed 40/40 with zero constraint violations. Voice, group ordering, and weather suggestions are not implemented.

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
| M1 | Signup/login, per-user cart and orders, profile (address, diet, allergens, city, budget) | ✅ |
| M2 | Restaurant search filters, dish menus, distance-based ETA and lifecycle simulator | ✅ |
| M3 | Typed MCP input/output schemas, per-user bearer auth, single-use confirmation ID | ✅ |
| M4 | Natural-language ordering, clarification, multi-turn quantity and swap edits, explicit confirmation | ✅ |
| M5 | Code-enforced diet, allergen, budget, high-value and catalogue-injection guardrails | ✅ |
| M6 | Reproducible 40-intent eval with success, violations, tool calls, latency and cost | ✅ (below) |
| G1 | Streamable HTTP MCP server and visible streaming tool-call trace | ✅ |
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

# Start the server (the app bootstraps the SQLite DB on startup)
# Windows:
.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
# macOS / Linux:
.venv/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` — the UI is served at `/`.

### Docker

```bash
cd twiggy
docker build -t twiggy-genie .
docker run --rm -p 8000:8000 -v twiggy-data:/app/data twiggy-genie
```

## REST endpoints

### Authentication and profile

- `POST /api/auth/signup`
- `POST /api/auth/login`
- `POST /api/auth/reset-password` (authenticated password change; current password required)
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
| `MCP_ISSUER_URL` | `http://127.0.0.1:8000` | Public origin advertised by MCP auth metadata and accepted by the MCP host check; set to the deployed HTTPS origin |
| `DATABASE_URL` | *(empty)* | PostgreSQL URL. Set for Vercel; blank selects local SQLite |
| `TWIGGY_DB` | `data/twiggy.db` | Local SQLite path, used when `DATABASE_URL` is blank |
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

## Vercel deployment

The app has a Vercel FastAPI entrypoint in `pyproject.toml`. When importing this repository, set the Vercel project Root Directory to `twiggy`.

Vercel Functions do not provide durable local file storage, so connect a PostgreSQL database from the Vercel Marketplace (for example, Neon) and set `DATABASE_URL` to its pooled connection string. The app uses PostgreSQL when this variable is set and retains SQLite for local development. Do not use `TWIGGY_DB` as Vercel's production database.

Set `MCP_ISSUER_URL` to the deployed HTTPS origin and `CORS_ORIGINS` to the deployed site's origin. The MCP transport keeps DNS rebinding checks enabled and accepts the configured issuer and Vercel deployment host. `LLM_API_KEY` is optional; the offline planner works without it. Production verification on 2026-12-26 passed `GET /api/health` (120 restaurants), test-token creation, MCP bearer authentication, typed tool discovery, search, menu, cart, preview, rejection of an invalid confirmation id, and a simulated place/track/cancel lifecycle. The test order was cancelled.

## Evals (M6)

Run the local verification suites from `twiggy/`:

```bash
python -m scripts.evals
python -m scripts.verify_intents
python -m scripts.verify_contracts
python -m scripts.verify_acceptance
python -m scripts.verify_catalogue_requests
python -m scripts.verify_missing_items
python -m scripts.smoke_mcp
python -m scripts.verify_inprocess
```

Real results from the current code (40 intents, run against the offline planner):

| Metric | Value |
|--------|-------|
| Task success | **40 / 40 (100%)** — target ≥ 25/40 met |
| Constraint violations | **0** (diet, allergen, Jain, spice, budget, double-confirm all clean) |
| Avg tool calls / intent | **4.03** |
| Avg latency / intent | **33 ms** in the latest local fresh-DB run; varies with system load |
| Estimated cost | **₹ 0.00 / $0.00** for local deterministic/offline runs |

Six requests have no eligible catalogue item in the requested city or under the supplied constraints. The eval counts the agent's clear request for an alternative as a safe resolved outcome, and skips synthetic order confirmations for those cases. The eval intentionally disables external LLM calls so its result stays reproducible and costs $0. The live chat can use the optional OpenAI-compatible LLM when `LLM_API_KEY` is configured; the server-side guardrails still apply.

**Targeted intent verification (13/13 pass):** run `python -m scripts.verify_intents` from `twiggy/`, covering biryani, diet/allergen filters, high-value double-confirm, cart mutations, order lifecycle, tracking and cancellation.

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
scripts/            # sample-intent evals, API/MCP contract checks, isolated end-to-end verification
SUBMISSION_AUDIT.md # requirement-to-evidence matrix, test report, limitations, demo guide
Dockerfile          # local/container deployment entrypoint
dataset/            # the twiggy_genie_v1 catalogue (JSON + CSV)
.env.example        # documented environment template (.env* is git-ignored)
```

## Implemented and not implemented

### Implemented and verified

- Signup, login, profile, salted PBKDF2 password hashes, and per-user bearer tokens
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
- In-process REST and official MCP SDK verification using an isolated temporary SQLite database

### Remaining work / limitations

- Production HTTPS deployment and public hosting are not configured for a permanent URL
- Live signed-in browser walkthrough remains unverified; the app is at its sign-in screen and requires the user to sign in manually before UI ordering can be exercised
- Voice in/out, Hinglish-specific handling, weather/time suggestions and group sharing are not implemented
- Authenticated password changes rotate the account token; email-based account recovery is not configured
- Static bearer tokens do not expire; password changes rotate the account token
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

- Claude Code and GitHub Copilot were used as development assistants for implementation, debugging, and documentation. The catalogue dataset was provided with the competition.
- The runtime LLM integration is optional and uses an OpenAI-compatible endpoint. The checked-in eval numbers come from the deterministic in-repo planner and do not depend on an external model or API key.

---
AI assistance: Claude Code and GitHub Copilot.
