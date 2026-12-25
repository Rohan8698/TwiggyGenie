"""End-to-end acceptance checks for the exact problem-statement flow."""
import json
import os
import tempfile

from backend import agent, catalog, config, services
from backend.database import Store


def check(name, condition, detail=""):
    print(json.dumps({"check": name, "pass": bool(condition), "detail": detail}))
    return bool(condition)


def main():
    ok = True
    with tempfile.TemporaryDirectory(prefix="twiggy-accept-") as temp_dir:
        config.DB_PATH = os.path.join(temp_dir, "acceptance.db")
        os.environ["LLM_API_KEY"] = ""
        config.LLM_API_KEY = ""
        agent.LLM_API_KEY = ""
        services.bootstrap()

        user = Store().create_user({
            "diet": "veg", "allergens": ["peanut"], "city": "Hyderabad",
            "budget": 500, "address": "Test Address",
        })

        closed_dish = None
        over_budget_dish = None
        for dish in catalog.all_dishes().values():
            restaurant = catalog.restaurant(dish.restaurant_id)
            if not restaurant.is_open and closed_dish is None:
                closed_dish = dish
            if dish.price > 500 and over_budget_dish is None:
                over_budget_dish = dish

        if closed_dish:
            try:
                services.add_to_cart(user, closed_dish.id, 1)
                ok &= check("closed_restaurant_blocked", False)
            except Exception as exc:
                ok &= check("closed_restaurant_blocked", "closed" in str(exc).lower(), str(exc))

        if over_budget_dish:
            try:
                services.add_to_cart(user, over_budget_dish.id, 1)
                ok &= check("budget_blocked", False)
            except Exception as exc:
                ok &= check("budget_blocked", "budget" in str(exc).lower(), str(exc))

        services.clear_cart(user)
        quantity = agent.AgentSession(user)
        first = agent.run_agent(user, "order paneer biryani under 500", quantity)
        if first.get("pending_confirm") or services.cart_preview(user).get("items"):
            edited = agent.run_agent(user, "make it two", quantity)
            cart = services.cart_preview(user)
            ok &= check(
                "make_it_two_and_reconfirm",
                bool(cart["items"] and cart["items"][0]["qty"] == 2)
                and edited.get("pending_confirm") is True
                and "confirm to place" in edited.get("summary", "").lower(),
                str({"cart": cart["items"], "summary": edited.get("summary")}),
            )

        cart = services.cart_preview(user)
        if cart["items"]:
            old = cart["items"][0]
            same_restaurant_dishes = [
                d for d in catalog.dishes_for(cart["restaurant"]["id"])
                if d.id != old["dish_id"]
                and (user["profile"]["diet"] == "nonveg" or d.veg_type in ("veg", "egg") if user["profile"]["diet"] == "eggetarian" else d.veg_type == "veg")
                and not set(d.allergens).intersection(set(user["profile"].get("allergens", [])))
            ]
            if same_restaurant_dishes:
                candidate = same_restaurant_dishes[0]
                try:
                    result = services.swap_dish(user, old["dish_id"], candidate.id)
                    ok &= check("same_restaurant_swap", bool(result["dish"]), candidate.name)
                except Exception as exc:
                    ok &= check("same_restaurant_swap", False, str(exc))

        services.clear_cart(user)
        safe = agent.run_agent(user, "order paneer biryani under 500", agent.AgentSession(user))
        preview = services.preview_order(user)
        try:
            placed = services.place_order(user, preview["confirmation_id"], double_confirm=False)
            ok &= check("placed_order", bool(placed.get("id")), placed.get("id"))
            oid = placed["id"]
            advanced = services.advance_order(user, oid)
            ok &= check("demo_advance", advanced["state"] != "PLACED", advanced["state"])
            cancelled = services.cancel_order(user, oid)
            ok &= check("cancel_accepted_or_placed", cancelled["state"] == "CANCELLED", cancelled["state"])
            advanced_again = services.advance_order(user, oid)
            ok &= check("cancelled_not_advanced", advanced_again["state"] == "CANCELLED", advanced_again["state"])
        except Exception as exc:
            ok &= check("lifecycle_acceptance", False, str(exc))

    print(json.dumps({"ACCEPTANCE_FLOW": "PASS" if ok else "FAIL"}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
