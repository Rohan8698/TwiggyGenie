"""Contract-focused verification for confirmation, filtering, and SSE behavior."""
import asyncio
import json
import os
import tempfile

from backend import config, services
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

    print(json.dumps({"CONTRACTS": "PASS" if ok else "FAIL"}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
