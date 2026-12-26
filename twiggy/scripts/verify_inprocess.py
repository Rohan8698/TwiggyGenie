"""Isolated REST + chat + MCP verification without opening a network port.

All state lives in a temporary SQLite database. The MCP assertions use the
official Python client over httpx's in-process ASGI transport.
"""
from __future__ import annotations

import asyncio
import json
import os
import tempfile

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from backend import agent, config, services
from backend.database import Store


def check(name: str, passed: bool, detail: str = "") -> bool:
    print(json.dumps({"check": name, "pass": bool(passed), "detail": detail}))
    return bool(passed)


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.split("\n\n"):
        kind, data = None, ""
        for line in block.splitlines():
            if line.startswith("event:"):
                kind = line[6:].strip()
            elif line.startswith("data:"):
                data += line[5:].strip()
        if kind and data:
            events.append((kind, json.loads(data)))
    return events


async def main_async() -> int:
    with tempfile.TemporaryDirectory(prefix="twiggy-inprocess-") as temp_dir:
        config.DB_PATH = os.path.join(temp_dir, "verify.db")
        services.bootstrap()
        from backend.app import app, orders_stream

        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        old_llm_key = agent.LLM_API_KEY
        agent.LLM_API_KEY = ""
        ok = True
        try:
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(
                    transport=transport, base_url="http://127.0.0.1:8000"
                ) as client:
                    signup = await client.post("/api/auth/signup", json={
                        "email": "integration@example.test",
                        "password": "test-password-123",
                        "profile": {
                            "diet": "nonveg", "allergens": [], "city": "Hyderabad",
                            "budget": 500, "address": "Test Street",
                        },
                    })
                    ok &= check("signup_and_profile", signup.status_code == 200)
                    token = signup.json().get("token", "")
                    auth = {"Authorization": f"Bearer {token}"}
                    ok &= check("auth_required", (await client.get("/api/me")).status_code == 401)
                    bad_login = await client.post("/api/auth/login", json={
                        "email": "integration@example.test", "password": "wrong-password",
                    })
                    ok &= check("invalid_login_rejected", bad_login.status_code == 401)
                    login = await client.post("/api/auth/login", json={
                        "email": "INTEGRATION@example.test", "password": "test-password-123",
                    })
                    ok &= check("login_casefolds_email", login.status_code == 200)

                    profile = (await client.get("/api/me", headers=auth)).json()["profile"]
                    ok &= check(
                        "profile_fields_persisted",
                        profile.get("city") == "Hyderabad" and profile.get("budget") == 500
                        and profile.get("diet") == "nonveg" and profile.get("address") == "Test Street",
                    )
                    invalid_profile = await client.put(
                        "/api/me", headers=auth, json={"city": "Atlantis"}
                    )
                    ok &= check("invalid_profile_rejected", invalid_profile.status_code == 422)

                    search = await client.get(
                        "/api/restaurants", headers=auth,
                        params={"city": "Hyderabad", "dish_contains": "biryani", "limit": 120},
                    )
                    hits = search.json().get("results", [])
                    ok &= check(
                        "named_dish_search", search.status_code == 200 and bool(hits)
                        and all(h["city"] == "Hyderabad" and h["eligible_dishes"] > 0 for h in hits),
                    )
                    menu = await client.get(
                        f"/api/restaurants/{hits[0]['restaurant_id']}/menu", headers=auth
                    )
                    ok &= check("menu_api", menu.status_code == 200 and bool(menu.json().get("dishes")))

                    cart0 = await client.get("/api/cart", headers=auth)
                    ok &= check("cart_starts_empty", cart0.status_code == 200 and not cart0.json()["items"])

                    greeting = await client.post(
                        "/api/chat", headers=auth,
                        json={"message": "hi", "session_id": "greeting-empty-check"},
                    )
                    greeting_events = parse_sse(greeting.text)
                    greeting_text = next(
                        (payload for kind, payload in greeting_events if kind == "text"), {}
                    )
                    greeting_cart = (await client.get("/api/cart", headers=auth)).json()
                    ok &= check(
                        "chat_greeting_asks_without_adding_a_dish",
                        greeting.status_code == 200 and greeting_cart.get("items") == []
                        and not greeting_text.get("tool_calls")
                        and "what would you like to eat" in greeting_text.get("summary", "").lower(),
                        greeting_text.get("summary", ""),
                    )

                    dish = menu.json()["dishes"][0]
                    added = await client.post(
                        "/api/cart/add", headers=auth,
                        json={"dish_id": dish["id"], "qty": 1},
                    )
                    ok &= check("cart_add", added.status_code == 200)
                    preview = await client.post("/api/orders/preview", headers=auth)
                    confirmation_id = preview.json().get("confirmation_id")
                    ok &= check("order_preview_mints_confirmation", preview.status_code == 200 and bool(confirmation_id))
                    no_confirmation = await client.post("/api/orders", headers=auth, json={})
                    wrong_confirmation = await client.post(
                        "/api/orders", headers=auth, json={"confirmation_id": "CONF-INVALID"}
                    )
                    ok &= check(
                        "order_requires_valid_confirmation",
                        no_confirmation.status_code == 422 and wrong_confirmation.status_code == 400,
                    )
                    placed = await client.post(
                        "/api/orders", headers=auth,
                        json={"confirmation_id": confirmation_id},
                    )
                    order_id = placed.json().get("id")
                    ok &= check("place_and_track_order", placed.status_code == 200 and bool(order_id))
                    tracked = await client.get(f"/api/orders/{order_id}", headers=auth)
                    ok &= check("order_lifecycle_read", tracked.status_code == 200 and bool(tracked.json().get("state")))
                    prefs = await client.get("/api/preferences", headers=auth)
                    ok &= check("preference_memory", prefs.status_code == 200 and prefs.json().get("order_count") == 1)
                    stream_response = await orders_stream(order_id, Store().authenticate_token(token))
                    stream_iter = stream_response.body_iterator
                    first_event = await anext(stream_iter)
                    await stream_iter.aclose()
                    ok &= check(
                        "order_status_sse",
                        "event: order" in first_event and order_id in first_event,
                    )

                    # A second user must see neither the first user's cart nor order.
                    second = await client.post("/api/eval/token", json={
                        "diet": "veg", "allergens": ["peanuts"], "city": "Mumbai", "budget": 500,
                    })
                    second_auth = {"Authorization": f"Bearer {second.json()['token']}"}
                    second_cart = (await client.get("/api/cart", headers=second_auth)).json()
                    second_orders = (await client.get("/api/orders", headers=second_auth)).json()
                    ok &= check(
                        "per_user_cart_and_order_isolation",
                        second_cart.get("items") == [] and all(o.get("id") != order_id for o in second_orders),
                    )

                    # Reproduce the reported stale-cart case against the real REST+SSE path.
                    fish = next(d for d in services.all_dishes().values() if "fish fry" in d.name.casefold())
                    await client.post(
                        "/api/cart/clear", headers=auth,
                    )
                    await client.post(
                        "/api/cart/add", headers=auth,
                        json={"dish_id": fish.id, "qty": 1},
                    )
                    stream = await client.post(
                        "/api/chat", headers=auth,
                        json={"message": "biryani", "session_id": "stale-cart-check"},
                    )
                    events = parse_sse(stream.text)
                    response = next((payload for kind, payload in events if kind == "text"), {})
                    after = (await client.get("/api/cart", headers=auth)).json()
                    summary = response.get("summary", "").lower()
                    ok &= check(
                        "chat_blocks_wrong_dish_with_existing_cart",
                        stream.status_code == 200 and "fish fry" not in summary
                        and "your cart is unchanged" in summary
                        and bool(after.get("items"))
                        and after["items"][0].get("dish_id") == fish.id,
                        response.get("summary", ""),
                    )

                    salad_stream = await client.post(
                        "/api/chat", headers=auth,
                        json={"message": "healthy veg salad", "session_id": "stale-salad-check"},
                    )
                    salad_events = parse_sse(salad_stream.text)
                    salad_response = next(
                        (payload for kind, payload in salad_events if kind == "text"), {}
                    )
                    salad_cart = (await client.get("/api/cart", headers=auth)).json()
                    salad_summary = salad_response.get("summary", "").lower()
                    ok &= check(
                        "chat_blocks_salad_from_existing_fish_cart",
                        salad_stream.status_code == 200
                        and "different restaurant" in salad_summary
                        and "your cart is unchanged" in salad_summary
                        and bool(salad_cart.get("items"))
                        and salad_cart["items"][0].get("dish_id") == fish.id,
                        salad_response.get("summary", ""),
                    )

                    # A typed "no" declines the visible preview instead of being
                    # searched as a dish, and a later "yes" cannot revive it.
                    await client.post("/api/cart/clear", headers=auth)
                    orders_before_decline = (await client.get("/api/orders", headers=auth)).json()
                    llm_available = agent.llm_available
                    agent.llm_available = lambda: False
                    try:
                        first_preview = await client.post(
                            "/api/chat", headers=auth,
                            json={"message": "fish fry", "session_id": "decline-confirmation-check"},
                        )
                        first_preview_events = parse_sse(first_preview.text)
                        first_preview_text = next(
                            (payload for kind, payload in first_preview_events if kind == "text"), {}
                        )
                        cart_before_decline = (await client.get("/api/cart", headers=auth)).json()
                        greeted_pending = await client.post(
                            "/api/chat", headers=auth,
                            json={"message": "hello", "session_id": "decline-confirmation-check"},
                        )
                        greeted_pending_events = parse_sse(greeted_pending.text)
                        greeted_pending_text = next(
                            (payload for kind, payload in greeted_pending_events if kind == "text"), {}
                        )
                        cart_after_greeting = (await client.get("/api/cart", headers=auth)).json()
                        ok &= check(
                            "chat_greeting_preserves_pending_preview",
                            greeted_pending.status_code == 200
                            and greeted_pending_text.get("pending_confirm") is True
                            and not greeted_pending_text.get("tool_calls")
                            and cart_after_greeting.get("items") == cart_before_decline.get("items")
                            and "preview is ready" in greeted_pending_text.get("summary", "").lower(),
                            greeted_pending_text.get("summary", ""),
                        )
                        declined = await client.post(
                            "/api/chat", headers=auth,
                            json={"message": "no", "session_id": "decline-confirmation-check"},
                        )
                        declined_events = parse_sse(declined.text)
                        declined_text = next(
                            (payload for kind, payload in declined_events if kind == "text"), {}
                        )
                        after_decline = (await client.get("/api/cart", headers=auth)).json()
                        cart_before_lines = [
                            (item.get("dish_id"), item.get("qty"))
                            for item in cart_before_decline.get("items", [])
                        ]
                        cart_after_lines = [
                            (item.get("dish_id"), item.get("qty"))
                            for item in after_decline.get("items", [])
                        ]
                        yes_after_decline = await client.post(
                            "/api/chat", headers=auth,
                            json={"message": "yes", "session_id": "decline-confirmation-check"},
                        )
                        yes_after_events = parse_sse(yes_after_decline.text)
                        yes_after_text = next(
                            (payload for kind, payload in yes_after_events if kind == "text"), {}
                        )
                        orders_after_decline = (await client.get("/api/orders", headers=auth)).json()
                        ok &= check(
                            "chat_no_declines_preview_without_search_or_order",
                            first_preview.status_code == 200
                            and first_preview_text.get("pending_confirm") is True
                            and declined.status_code == 200
                            and declined_text.get("declined") is True
                            and "won't place" in declined_text.get("summary", "").lower()
                            and not declined_text.get("tool_calls")
                            and cart_after_lines == cart_before_lines
                            and yes_after_decline.status_code == 200
                            and not yes_after_text.get("placed")
                            and "isn't an order waiting" in yes_after_text.get("summary", "").lower()
                            and len(orders_after_decline) == len(orders_before_decline),
                            json.dumps({
                                "declined": declined_text.get("summary"),
                                "later_yes": yes_after_text.get("summary"),
                                "orders_before": len(orders_before_decline),
                                "orders_after": len(orders_after_decline),
                                "first_pending": first_preview_text.get("pending_confirm"),
                                "declined_flag": declined_text.get("declined"),
                                "decline_tools": declined_text.get("tool_calls"),
                                "cart_before": cart_before_lines,
                                "cart_after": cart_after_lines,
                                "placed_after_no": yes_after_text.get("placed"),
                            }),
                        )
                    finally:
                        agent.llm_available = llm_available

                    # Exact spelling from the user screenshot: after a clear,
                    # "biriyani" must add a biryani dish, never a broad fallback.
                    await client.post("/api/cart/clear", headers=auth)
                    misspelled = await client.post(
                        "/api/chat", headers=auth,
                        json={"message": "biriyani", "session_id": "biriyani-spelling-check"},
                    )
                    misspelled_events = parse_sse(misspelled.text)
                    misspelled_response = next(
                        (payload for kind, payload in misspelled_events if kind == "text"), {}
                    )
                    biriyani_cart = (await client.get("/api/cart", headers=auth)).json()
                    biriyani_names = [
                        item.get("name", "").casefold()
                        for item in biriyani_cart.get("items", [])
                    ]
                    ok &= check(
                        "chat_biriyani_alias_adds_matching_dish",
                        misspelled.status_code == 200 and bool(biriyani_names)
                        and all("biryani" in name for name in biriyani_names)
                        and "fish fry" not in misspelled_response.get("summary", "").casefold(),
                        json.dumps({"summary": misspelled_response.get("summary"), "items": biriyani_names}),
                    )

                    await client.post("/api/cart/clear", headers=auth)
                    dal_response = await client.post(
                        "/api/chat", headers=auth,
                        json={"message": "dal", "session_id": "unavailable-dal-check"},
                    )
                    dal_events = parse_sse(dal_response.text)
                    dal_text = next((payload for kind, payload in dal_events if kind == "text"), {})
                    dal_cart = (await client.get("/api/cart", headers=auth)).json()
                    dal_summary = dal_text.get("summary", "").casefold()
                    ok &= check(
                        "chat_named_dal_reports_city_unavailability",
                        dal_response.status_code == 200 and dal_cart.get("items") == []
                        and "dal" in dal_summary and "hyderabad" in dal_summary
                        and "another dish" in dal_summary,
                        dal_text.get("summary", ""),
                    )

                    lassi_response = await client.post(
                        "/api/chat", headers=auth,
                        json={"message": "lassi", "session_id": "unsupported-lassi-check"},
                    )
                    lassi_events = parse_sse(lassi_response.text)
                    lassi_text = next((payload for kind, payload in lassi_events if kind == "text"), {})
                    lassi_cart = (await client.get("/api/cart", headers=auth)).json()
                    lassi_summary = lassi_text.get("summary", "").casefold()
                    ok &= check(
                        "chat_unsupported_lassi_never_substitutes_fish",
                        lassi_response.status_code == 200 and lassi_cart.get("items") == []
                        and "lassi" in lassi_summary and "didn't add anything" in lassi_summary,
                        lassi_text.get("summary", ""),
                    )

                    wrong_change = await client.post(
                        "/api/auth/reset-password", headers=auth,
                        json={"current_password": "wrong-password", "password": "new-test-password-456"},
                    )
                    changed = await client.post(
                        "/api/auth/reset-password", headers=auth,
                        json={"current_password": "test-password-123", "password": "new-test-password-456"},
                    )
                    rotated_token = changed.json().get("token", "")
                    old_token_rejected = (await client.get("/api/me", headers=auth)).status_code == 401
                    new_login = await client.post("/api/auth/login", json={
                        "email": "integration@example.test", "password": "new-test-password-456",
                    })
                    ok &= check(
                        "password_change_requires_current_and_rotates_token",
                        wrong_change.status_code == 401 and changed.status_code == 200
                        and bool(rotated_token) and old_token_rejected and new_login.status_code == 200,
                    )

                # Exercise the official MCP client against the same isolated app.
                second_token = second.json()["token"]
                mcp_http = httpx.AsyncClient(
                    transport=transport, base_url="http://127.0.0.1:8000",
                    headers={"Authorization": f"Bearer {second_token}"}, timeout=10,
                )
                async with streamable_http_client(
                    "http://127.0.0.1:8000/mcp/", http_client=mcp_http
                ) as (read_stream, write_stream, _meta):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        tools = (await session.list_tools()).tools
                        names = {tool.name for tool in tools}
                        required = {
                            "search_restaurants", "get_menu", "add_to_cart", "view_cart",
                            "preview_order", "place_order", "track_order", "cancel_order",
                        }
                        tool_by_name = {tool.name: tool for tool in tools}
                        typed = all(
                            isinstance(tool_by_name[name].inputSchema, dict)
                            and tool_by_name[name].inputSchema.get("type") == "object"
                            and tool_by_name[name].outputSchema is not None
                            for name in required
                        )
                        ok &= check(
                            "mcp_real_client_and_typed_tools",
                            required <= names and typed,
                            str(sorted(names)),
                        )

                        async def call(name: str, arguments: dict) -> dict:
                            result = await session.call_tool(name, arguments)
                            return json.loads(result.content[0].text)

                        search_mcp = await call(
                            "search_restaurants", {"city": "Mumbai", "dish_contains": "biryani", "limit": 10}
                        )
                        rid = search_mcp["results"][0]["restaurant_id"]
                        menu_mcp = await call("get_menu", {"restaurant_id": rid})
                        dish_mcp = menu_mcp["dishes"][0]["id"]
                        add_mcp = await call("add_to_cart", {"dish_id": dish_mcp, "qty": 1})
                        cart_mcp = await call("view_cart", {})
                        prev_mcp = await call("preview_order", {})
                        place_mcp = await call("place_order", {"confirmation_id": prev_mcp["confirmation_id"]})
                        track_mcp = await call("track_order", {"order_id": place_mcp["id"]})
                        ok &= check(
                            "mcp_search_menu_cart_preview_place_track",
                            search_mcp.get("ok") and menu_mcp.get("ok") and add_mcp.get("ok")
                            and cart_mcp.get("ok") and prev_mcp.get("ok") and place_mcp.get("ok")
                            and track_mcp.get("ok"),
                        )
                await mcp_http.aclose()

                no_auth = httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8000", timeout=10)
                try:
                    async with streamable_http_client(
                        "http://127.0.0.1:8000/mcp/", http_client=no_auth
                    ) as (read_stream, write_stream, _meta):
                        async with ClientSession(read_stream, write_stream) as session:
                            await session.initialize()
                    auth_rejected = False
                except Exception:
                    auth_rejected = True
                finally:
                    await no_auth.aclose()
                ok &= check("mcp_rejects_missing_bearer", auth_rejected)
        finally:
            agent.LLM_API_KEY = old_llm_key

    print(json.dumps({"INPROCESS_VERIFICATION": "PASS" if ok else "FAIL"}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main_async()))
