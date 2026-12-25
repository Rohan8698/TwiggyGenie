"""Verify catalogue-positive and catalogue-absent natural-language requests."""
import json
import os
import tempfile

from backend import agent, config, services
from backend.database import Store


def main():
    ok = True
    with tempfile.TemporaryDirectory(prefix="twiggy-catalogue-") as temp_dir:
        config.DB_PATH = os.path.join(temp_dir, "catalogue.db")
        os.environ["LLM_API_KEY"] = ""
        config.LLM_API_KEY = ""
        agent.LLM_API_KEY = ""
        services.bootstrap()

        cases = [
            ("healthy veg salad", True),
            ("i want to have kichdi", False),
            ("i want tiffin", False),
            ("pizza please", False),
            ("order dosa", True),
        ]

        for text, should_add in cases:
            user = Store().create_user({
                "diet": "veg", "allergens": [], "city": "Hyderabad",
                "budget": 500, "address": "",
            })
            session = agent.AgentSession(user)
            result = agent.run_agent(user, text, session)
            cart = services.cart_preview(user)
            if should_add:
                passed = bool(cart["items"])
            else:
                passed = bool(result.get("refused_absent")) and not cart["items"]
            ok &= passed
            print(json.dumps({
                "request": text,
                "pass": passed,
                "cart_items": len(cart["items"]),
                "summary": result.get("summary"),
            }))

    print(json.dumps({"CATALOGUE_REQUESTS": "PASS" if ok else "FAIL"}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
