"""Contract-focused verification for confirmation, filtering, and SSE behavior."""
import asyncio
import json
import os
import tempfile

from backend import agent, config, services
from backend.database import Store


def fail(name, detail=""):
    print(json.dumps({"check": name, "pass": False, "detail": detail}))
    return False


def check(name, condition, detail=""):
    print(json.dumps({"check": name, "pass": bool(condition), "detail": detail}))
    return bool(condition)


def main():
    with tempfile.TemporaryDirectory(prefix="twiggy-contract-") as temp_dir:
        config.DB_PATH = os.path.join(temp_dir, "contract.db")
        services.bootstrap()
        ok = True
        ok &= check(
            "mcp_origin_uses_vercel_production_domain",
            config.resolve_mcp_issuer_url({
                "VERCEL_PROJECT_PRODUCTION_URL": "twiggy-one-pi.vercel.app",
                "VERCEL_URL": "twiggy-preview-hash.vercel.app",
            }) == "https://twiggy-one-pi.vercel.app",
        )
        ok &= check(
            "mcp_origin_allows_explicit_override",
            config.resolve_mcp_issuer_url({
                "MCP_ISSUER_URL": "https://orders.example.test/",
                "VERCEL_PROJECT_PRODUCTION_URL": "twiggy-one-pi.vercel.app",
            }) == "https://orders.example.test",
        )
        ok &= check(
            "mcp_origin_keeps_localhost_default",
            config.resolve_mcp_issuer_url({}) == "http://127.0.0.1:8000",
        )
        mcp_hosts = config.resolve_mcp_allowed_hosts({
            "MCP_ISSUER_URL": "https://twiggy-one-pi.vercel.app",
            "VERCEL_URL": "twiggy-deployment.vercel.app",
        })
        ok &= check(
            "mcp_transport_allows_stable_and_deployment_hosts",
            "twiggy-one-pi.vercel.app" in mcp_hosts
            and "twiggy-deployment.vercel.app" in mcp_hosts
            and "127.0.0.1:*" in mcp_hosts,
            str(mcp_hosts),
        )
        mcp_origins = config.resolve_mcp_allowed_origins({
            "MCP_ISSUER_URL": "https://twiggy-one-pi.vercel.app",
            "VERCEL_URL": "twiggy-deployment.vercel.app",
        })
        ok &= check(
            "mcp_transport_allows_matching_origins",
            "https://twiggy-one-pi.vercel.app" in mcp_origins
            and "https://twiggy-deployment.vercel.app" in mcp_origins,
            str(mcp_origins),
        )

        user = Store().create_user({
            "diet": "veg", "allergens": [], "city": "Hyderabad",
            "budget": 500, "address": "",
        })
        services.add_to_cart(user, "D1885", 1)
        preview = services.preview_order(user)
        services.update_qty(user, "D1885", 2)
        try:
            services.place_order(user, preview["confirmation_id"])
            ok &= fail("cart_drift_rejected")
        except Exception as exc:
            ok &= check("cart_drift_rejected", "changed" in str(exc) or "preview" in str(exc), str(exc))

        services.clear_cart(user)
        services.add_to_cart(user, "D1885", 10)
        high_preview = services.preview_order(user)
        try:
            services.place_order(user, high_preview["confirmation_id"])
            ok &= fail("high_value_requires_second_confirmation")
        except Exception as exc:
            ok &= check("high_value_requires_second_confirmation", "second" in str(exc).lower(), str(exc))

        try:
            placed = services.place_order(user, high_preview["confirmation_id"], double_confirm=True)
            ok &= check("high_value_double_confirm_places", bool(placed.get("id")), placed.get("id"))
        except Exception as exc:
            ok &= fail("high_value_double_confirm_places", str(exc))

        spicy = services.search_restaurants(
            user, city="Hyderabad", spice_level=2, headcount=4, limit=20
        )
        ok &= check("spice_headcount_search", spicy["count"] >= 0 and all(
            r["headcount"] == 4 for r in spicy["results"]
        ))

        llm_user = Store().create_user({
            "diet": "nonveg", "allergens": [], "city": "Hyderabad",
            "budget": 500, "address": "",
        })
        fish = next(d for d in services.all_dishes().values() if "fish fry" in d.name.casefold())
        services.add_to_cart(llm_user, fish.id, 1)
        cart_before = services.cart_preview(llm_user)
        fake_replies = iter([
            {"tool_calls": [{"id": "search-1", "function": {
                "name": "search_restaurants", "arguments": "{}",
            }}]},
            {"tool_calls": [{"id": "add-1", "function": {
                "name": "add_to_cart", "arguments": json.dumps({"dish_id": fish.id, "qty": 1}),
            }}]},
            {"content": "Picked Fish Fry for you."},
        ])
        old_key, old_llm_chat = agent.LLM_API_KEY, agent.llm_chat
        llm_turns = []
        try:
            agent.LLM_API_KEY = "contract-test-key"
            agent.llm_chat = lambda _messages, _tools: (llm_turns.append(1), next(fake_replies))[1]
            llm_session = agent.AgentSession(llm_user)
            llm_result = agent.run_agent(llm_user, "biriyani?", llm_session)
            search_call = next(c for c in llm_session.tool_calls if c["tool"] == "search_restaurants")
            rejected_add = next(c for c in llm_session.tool_calls if c["tool"] == "add_to_cart")
            cart_after = services.cart_preview(llm_user)
            ok &= check(
                "llm_named_dish_search_is_filtered",
                search_call["args"].get("dish_contains") == "biryani",
                str(search_call["args"]),
            )
            ok &= check(
                "llm_unrelated_dish_is_blocked_without_cart_mutation",
                cart_after.get("items") == cart_before.get("items")
                and "doesn't match" in rejected_add["result"].get("error", "").lower(),
                rejected_add["result"].get("error", ""),
            )
            ok &= check(
                "llm_cannot_claim_rejected_dish_was_added",
                len(llm_turns) == 2 and "couldn't add" in llm_result.get("summary", "").lower()
                and "picked fish fry" not in llm_result.get("summary", "").lower(),
                llm_result.get("summary", ""),
            )
        finally:
            agent.LLM_API_KEY, agent.llm_chat = old_key, old_llm_chat

        fallback_session = agent.AgentSession(llm_user)
        fallback_result = agent.run_agent(llm_user, "biryani", fallback_session)
        fallback_cart = services.cart_preview(llm_user)
        ok &= check(
            "fallback_named_dish_does_not_mix_restaurants",
            fallback_cart.get("items") == cart_before.get("items")
            and "clear it before switching restaurants" in fallback_result.get("summary", "").lower(),
            fallback_result.get("summary", ""),
        )

        llm_calls = []
        old_key, old_llm_chat = agent.LLM_API_KEY, agent.llm_chat
        try:
            agent.LLM_API_KEY = "contract-test-key"
            agent.llm_chat = lambda _messages, _tools: (llm_calls.append(1), {"content": "unexpected"})[1]
            unsupported_session = agent.AgentSession(llm_user)
            unsupported = agent.run_agent(llm_user, "lassi", unsupported_session)
            unsupported_cart = services.cart_preview(llm_user)
            ok &= check(
                "llm_unsupported_item_is_refused_before_tool_call",
                unsupported.get("refused") is True and "lassi" in unsupported.get("summary", "").lower()
                and not llm_calls and unsupported_cart.get("items") == cart_before.get("items"),
                unsupported.get("summary", ""),
            )
        finally:
            agent.LLM_API_KEY, agent.llm_chat = old_key, old_llm_chat

        greeting_calls = []
        old_key, old_llm_chat = agent.LLM_API_KEY, agent.llm_chat
        try:
            agent.LLM_API_KEY = "contract-test-key"
            agent.llm_chat = lambda *_args: (greeting_calls.append(1), {"content": "unexpected"})[1]
            greeting_session = agent.AgentSession(llm_user)
            greeting = agent.run_agent(llm_user, "hi", greeting_session)
            greeting_cart = services.cart_preview(llm_user)
            ok &= check(
                "greeting_bypasses_llm_and_preserves_existing_cart",
                not greeting_calls and not greeting.get("tool_calls")
                and greeting_cart.get("items") == cart_before.get("items")
                and "what would you like to eat" in greeting.get("summary", "").lower(),
                greeting.get("summary", ""),
            )
        finally:
            agent.LLM_API_KEY, agent.llm_chat = old_key, old_llm_chat

        services.clear_cart(llm_user)
        old_key = agent.LLM_API_KEY
        try:
            agent.LLM_API_KEY = ""
            high_session = agent.AgentSession(llm_user)
            high_first = agent.run_agent(llm_user, "order 10 chicken biryanis", high_session)
            high_second = agent.run_agent(llm_user, "yes", high_session)
            high_third = agent.run_agent(llm_user, "yes", high_session)
            high_order = (
                services.track_order(llm_user, high_session.last_order_id)
                if high_session.last_order_id else {}
            )
            ok &= check(
                "agent_high_value_requires_second_yes",
                high_first.get("pending_confirm") is True
                and high_second.get("reconfirm") is True
                and high_third.get("placed") is True
                and int(high_order.get("total", 0)) > agent.RECOMMENDATION_THRESHOLD,
                json.dumps({
                    "first": high_first.get("summary"),
                    "second": high_second.get("summary"),
                    "third": high_third.get("summary"),
                }),
            )
        finally:
            agent.LLM_API_KEY = old_key

    print(json.dumps({"CONTRACTS": "PASS" if ok else "FAIL"}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
