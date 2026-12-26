# Twiggy Genie

Twiggy Genie is a food-ordering demo with a FastAPI commerce backend, a web chat interface, and an authenticated Streamable HTTP MCP server. The sample catalogue contains 120 restaurants and 3,000 dishes.

Users can search menus, manage a cart, preview an order, and confirm it before placement. Server-side checks enforce diet, allergen, budget, restaurant availability, and high-value order rules. Orders can be tracked through the simulated delivery lifecycle.

The app works with its deterministic offline planner by default. An OpenAI-compatible LLM can be configured optionally.

## Run locally on Windows

```cmd
cd twiggy
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in a browser.

## Project documentation

- [Detailed setup, API, MCP, and evaluation instructions](twiggy/README.md)
- [Architecture](twiggy/ARCHITECTURE.md)
- [Submission audit and local test report](twiggy/SUBMISSION_AUDIT.md)

The application code, dataset, and verification scripts are in [`twiggy/`](twiggy/).
