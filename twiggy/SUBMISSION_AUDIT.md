# Twiggy Genie submission audit

Audit basis: the official Round 2 problem statement and scoring screenshots supplied in this chat, the repository source and bundled dataset, and the local checks listed below. This report does not claim private hidden-test results.

## Requirements and scoring map

| Requirement / scoring area | Points | Implementation | Evidence and status |
|---|---:|---|---|
| M1: auth and data model | 10 | Signup/login, profile fields, salted PBKDF2 password storage, bearer auth, per-user carts and orders | **Verified locally** by `scripts.verify_inprocess`: signup, case-insensitive login, profile persistence/validation, password change/token rotation, and cart/order isolation. |
| M2: Commerce API | 15 | Restaurant and menu search, city/cuisine/diet/allergen/price/rating/ETA/spice/headcount/dish filters, cart operations, closed-restaurant checks, order simulator | **Verified locally** by acceptance, eval, and in-process REST checks. The simulator supports the required lifecycle and cancellation. |
| M3: MCP server | 20 | Streamable HTTP MCP with typed inputs/outputs, per-user bearer verification, search/menu/cart/preview/place/track/cancel tools | **Verified with the official Python MCP client in-process**: required tools list, typed schemas, authenticated calls, order flow, and missing-token rejection pass. Claude Desktop/Cursor/MCP Inspector were not opened in this audit. |
| M4: Genie agent | 20 | Deterministic offline planner plus optional OpenAI-compatible tool loop; multi-turn quantity/swap/confirmation; SSE tool trace | **Verified locally** by 40/40 safe sample outcomes, targeted intent checks, acceptance checks, in-process chat regressions, and signed-in UI walkthrough. Six requests have no eligible catalogue item; the agent asks for an alternative instead of substituting. External LLM behavior is untested because no API key is configured. |
| M5: Guardrails | 15 | Code-enforced diet, allergen, per-dish budget, closed restaurant, high-value reconfirmation, named-dish matching, and catalogue-injection handling | **Verified locally**: zero recorded constraint violations; tests cover high-value double confirmation, named dish filtering, the “biriyani” spelling regression, and refusal of unsupported lassi without adding Fish Fry. Hidden competition tests remain unavailable. |
| M6: Evals | 10 | Reproducible runner over the 40 bundled intents with success, violations, calls, latency, and cost | **Verified locally**: 40/40 safe outcomes, zero violations, six unavailable/over-constrained requests clarified, 4.03 average tool calls, 46 ms average latency in the latest run, ₹0.00 offline estimate. The runner only supplies synthetic yes replies when the agent actually showed an eligible preview. |
| Engineering | 10 | FastAPI app, SQLite persistence, Dockerfile, README, architecture notes, regression/eval scripts | **Partially verified**: local startup/API/MCP and Python checks pass. No public deployment URL was created; GitHub visibility and creation date were not checked. |
| Bonus | up to +30 | Preference memory, visible streaming tool-call trace, live order status SSE, demo advance | **Implemented; local API and code paths present.** A live browser demonstration and public deployment are unverified. |

## Test report

| Test | Expected result | Actual result | Status |
|---|---|---|---|
| `python -m compileall -q backend scripts` | All Python modules compile | Passed | PASS |
| `python -m scripts.verify_contracts` | Confirmation, filtering, injected text, and mismatch guards hold | All contract checks passed, including high-value double confirmation and named-dish/cart-isolation guards | PASS |
| `python -m scripts.verify_acceptance` | Closed restaurant, budget, quantity, swap, order, advance, and cancellation workflows behave correctly | Acceptance flow passed | PASS |
| `python -m scripts.verify_catalogue_requests` | Catalogue-supported requests add matching dishes; absent items are refused | All listed cases passed | PASS |
| `python -m scripts.verify_missing_items` | Unsupported dishes are refused without adding a substitute | All listed cases passed | PASS |
| `python -m scripts.verify_intents` | Targeted agent intents pass | 13/13 passed | PASS |
| `python -m scripts.evals` | At least 25 of 40 sample intents succeed and report metrics | 40/40 safe outcomes; zero constraint violations; six unavailable requests ask for an alternative | PASS |
| `python -m scripts.verify_inprocess` | Isolated REST, chat/SSE, auth, confirmation, and official MCP SDK flow work | All checks passed using a temporary database; “no” leaves the cart unchanged and a later “yes” does not place the declined order | PASS |
| Inline JavaScript `node --check` | The single-page app script has valid JavaScript syntax | Passed | PASS |
| `python -m pip check` | Installed package requirements are consistent | No broken requirements found | PASS |
| Secret scan and `.env` check | No API-key/private-key patterns or tracked local `.env` file | No secret-like matches; only `.env.example` is tracked; local `.env` is absent | PASS |
| `git diff --check` | No whitespace errors in changed tracked files | Passed | PASS |
| Signed-in browser walkthrough, responsive sizes, console/network inspection | Real UI controls work and produce no browser errors | Signed-in UI verified: unsupported lassi refusal, cross-restaurant cart protection, explicit no/yes confirmation behavior, 10-item quantity and ₹2310 reconfirmation, normal yes-to-place, tracking, demo advance, and cancellation. No console errors or warnings. Responsive sizes and network inspection were not run. | PARTIAL |
| External LLM provider | Configured provider responds and handles failures | No API key is configured; live provider was not called | NOT TESTED |
| Public deployment and GitHub submission state | Live link and public repository satisfy challenge rules | No live URL or repository visibility/creation-date evidence available | NOT VERIFIED |

Latest eval metrics: 40/40 safe task outcomes (100%), 0 constraint violations, six safe unavailable-item clarifications, 4.03 average tool calls per intent, 46 ms average latency per intent in this run, and ₹0.00 estimated cost because the deterministic offline planner was used. Latency varies with local system load.

The automated in-process verification uses a disposable SQLite database. The signed-in browser walkthrough used the local demo database; its test cart was cleared afterward. The simulator has test orders from the walkthrough, including delivered and cancelled orders.

## Current limitations

- The app is running locally; public hosting and HTTPS deployment remain unconfigured.
- Mobile layout and browser network inspection remain untested. The desktop browser console showed no errors or warnings during the signed-in walkthrough.
- The offline deterministic planner is the active local mode. External LLM quality, latency, price, rate limits, and timeout handling were not tested against a provider.
- The bundled 40-intent eval is public sample coverage, not the competition’s hidden 15-task result.
- A user-provided GitHub repository’s public visibility and creation date are not verified. No push was performed.

## Judge demonstration sequence

1. Create an account with city, diet, allergies, budget, and address.
2. Ask for an exact dish, such as “biryani under ₹500”; inspect the cart preview and visible tool-call trace.
3. Edit quantity or request a swap, then confirm with “yes” only after reviewing the cart.
4. Follow the placed order and advance the simulator through its lifecycle.
5. Demonstrate an allergen/diet or budget refusal, the high-value reconfirmation, and the restaurant-data injection defense.
6. Connect an MCP client with a bearer token from `POST /api/eval/token`, then demonstrate search, menu, cart, preview, and confirmation-gated placement.

The UI sequence is suggested from implemented routes and passing local contract/eval evidence; it has not been run end-to-end in a browser in this audit.

## Local run commands

```powershell
cd C:\Users\rohan\Downloads\IndiaAIChallenge\twiggy
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`. For the MCP endpoint, use `http://127.0.0.1:8000/mcp/` and a bearer token from `POST /api/eval/token`. On deployment, set `MCP_ISSUER_URL` to the deployed public HTTPS origin.
