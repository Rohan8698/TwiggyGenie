"""Verify that catalogue-absent dish requests never substitute unrelated food."""
import json
import os
import tempfile

from backend import agent, config, services
from backend.database import Store


ABSENT_REQUESTS = [
    "i want to have kichdi",
    "i want tiffin",
    "pizza please",
    "burger for lunch",
    "pasta under 300",
    "samosa please",
    "soup please",
]


def main():
    ok = True
    with tempfile.TemporaryDirectory(prefix="twiggy-missing-") as temp_dir:
        config.DB_PATH = os.path.join(temp_dir, "missing.db")
        os.environ["LLM_API_KEY"] = ""
        config.LLM_API_KEY = ""
        agent.LLM_API_KEY = ""
        services.bootstrap()

        user = Store().create_user({
            "diet": "veg", "allergens": [], "city": "Hyderabad",
            "budget": 500, "address": "",
        })

        for text in ABSENT_REQUESTS:
            session = agent.AgentSession(user)
            result = agent.run_agent(user, text, session)
            cart = services.cart_preview(user)
            passed = bool(result.get("refused_absent")) and not cart["items"]
            ok &= passed
            print(json.dumps({
                "request": text,
                "pass": passed,
                "summary": result.get("summary"),
            }))

    print(json.dumps({"ABSENT_ITEMS": "PASS" if ok else "FAIL"}))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
