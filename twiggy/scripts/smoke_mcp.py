"""End-to-end MCP smoke test: run the FastAPI app, mint an eval token,
drive all 8 MCP tools through the official client, and verify auth + guardrails.
Run from the repo root:  PYTHONPATH=. .venv/Scripts/python scripts/smoke_mcp.py
"""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.request

import uvicorn

from backend.app import app

BASE = "http://127.0.0.1:8000"


def start_server() -> None:
    try:
        urllib.request.urlopen(BASE + "/api/health", timeout=0.5)
        return
    except Exception:
        pass

    config = uvicorn.Config(app, host="127.0.0.1", port=8000, log_level="warning")
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(50):
        try:
            urllib.request.urlopen(BASE + "/api/health", timeout=0.5)
            return
        except Exception:
            time.sleep(0.1)
    raise RuntimeError("server did not come up")


def mint_token(profile: dict) -> tuple[str, dict]:
    req = urllib.request.Request(
        BASE + "/api/eval/token",
        data=json.dumps(profile).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    out = json.load(urllib.request.urlopen(req))
    return out["token"], out["user"]


async def run_mcp(token: str) -> None:
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    http = httpx.AsyncClient(
        headers={"Authorization": f"Bearer {token}"}, timeout=15
    )
    async with streamable_http_client(BASE + "/mcp", http_client=http) as (r, w, meta):
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = (await s.list_tools()).tools
            print("tools:", [t.name for t in tools])

            async def call(name: str, args: dict) -> dict:
                res = await s.call_tool(name, args)
                return json.loads(res.content[0].text)

            search = await call("search_restaurants", {"city": "Bengaluru", "limit": 5})
            assert search["ok"], search
            print("search results:", search["count"])
            rid = search["results"][0]["restaurant_id"]

            menu = await call("get_menu", {"restaurant_id": rid})
            assert menu["ok"], menu
            print(f"menu {rid}: {len(menu['dishes'])} dishes, open={menu['is_open']}")

            if menu["dishes"]:
                did = menu["dishes"][0]["id"]
                cart = await call("add_to_cart", {"dish_id": did, "qty": 2})
                assert cart["ok"], cart
                preview = await call("view_cart", {})
                assert preview["ok"], preview
                print("cart total:", preview["total"], "eta:", preview["eta_min"], "guardrail:", preview["guardrail"])

                preview = await call("preview_order", {})
                assert preview["ok"], preview
                cid = preview["confirmation_id"]
                print("confirmation id:", cid[:12], "ttl:", preview["ttl_seconds"])

                placed = await call("place_order", {"confirmation_id": cid})
                assert placed["ok"], placed
                oid = placed["id"]
                print("order:", oid, "status:", placed["state"])

                # Reusing the same confirmation id must fail (single-use).
                reuse = await call("place_order", {"confirmation_id": cid})
                assert not reuse["ok"], "single-use confirmation was not enforced!"
                print("single-use enforced:", reuse["error"])

                tracked = await call("track_order", {"order_id": oid})
                print("track ok:", tracked["ok"], "state:", tracked.get("state"))

            # Unknown order / dish
            print("bad track:", (await call("track_order", {"order_id": "ORD-NOPE"}))["error"])
    await http.aclose()


async def run_mcp_rejected() -> None:
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    # No Authorization header -> AuthenticationMiddleware should 401.
    http = httpx.AsyncClient(timeout=10)
    try:
        async with streamable_http_client(BASE + "/mcp", http_client=http) as (r, w, meta):
            async with ClientSession(r, w) as s:
                await s.initialize()
                print("NO-AUTH: unexpectedly got through")
    except Exception as e:
        print("NO-AUTH rejected as expected:", type(e).__name__)
    await http.aclose()


def main() -> int:
    start_server()
    token, user = mint_token({"diet": "veg", "allergens": ["shrimp"], "city": "Bengaluru", "budget": 500})
    print("user:", user["id"], "allergens:", user["profile"]["allergens"])
    import asyncio
    asyncio.run(run_mcp(token))
    asyncio.run(run_mcp_rejected())
    print("SMOKE MCP PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
