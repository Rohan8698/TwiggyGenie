"""Twiggy Commerce API + eval-token endpoint (FastAPI)."""
from __future__ import annotations

import json
import secrets
import threading
import uuid
from contextlib import asynccontextmanager
import asyncio
from queue import Queue
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from pydantic import BaseModel, Field

from . import agent, catalog, mcp_server, services
from .config import CORS_ORIGINS, ROOT
from .database import Store, get_db, init_db
from .models import UserProfile
from .security import hash_password

@asynccontextmanager
async def _lifespan(_app):
    services.bootstrap()
    # The mounted Starlette MCP sub-app's own lifespan (which enters
    # session_manager.run()) is never invoked when mounted, so the host
    # app must run the manager itself or every /mcp request 500s with
    # "Task group is not initialized".
    async with mcp_server.mcp.session_manager.run():
        yield


app = FastAPI(title="Twiggy Commerce API", version="1.0", lifespan=_lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS.split(",") if CORS_ORIGINS != "*" else ["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
store = Store()

# Mount the MCP streamable-HTTP app under /mcp; its session manager's
# task group is initialized by _lifespan above.
app.mount("/mcp", mcp_server.asgi_app())


# ---------------------------------------------------------------- auth

class SignupIn(BaseModel):
    email: str
    password: str = Field(min_length=8)
    profile: UserProfile = Field(default_factory=UserProfile)


class LoginIn(BaseModel):
    email: str
    password: str


class ResetPasswordIn(BaseModel):
    current_password: str
    password: str = Field(min_length=8)


def _hash(pw: str) -> str:
    return hash_password(pw)


@app.post("/api/auth/signup")
def signup(body: SignupIn):
    email = body.email.strip().lower()
    with get_db() as db:
        exists = db.execute("SELECT 1 FROM users WHERE email=?", (email,)).fetchone()
    if exists:
        raise HTTPException(409, "email already registered")
    user = store.create_user(
        body.profile.model_dump(),
        email=email,
        password_hash=_hash(body.password),
    )
    return {"user": user, "token": user["token"]}


@app.post("/api/auth/login")
def login(body: LoginIn):
    email = body.email.strip().lower()
    password = body.password
    user = store.authenticate_password_migrating(
        email,
        password,
    )
    if user is None:
        raise HTTPException(401, "invalid email or password")
    return {"user": user, "token": user["token"]}


@app.post("/api/auth/reset-password")
def reset_password(body: ResetPasswordIn, authorization: Optional[str] = Header(None)):
    user = current_user(authorization)
    if not store.change_password(user["id"], body.current_password, _hash(body.password)):
        raise HTTPException(401, "current password is incorrect")
    store.rotate_user_token(user["id"])
    updated = store.get_user(user["id"])
    return {"user": updated, "token": updated["token"]}


def current_user(authorization: Optional[str] = Header(None)) -> dict:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "missing bearer token")
    token = authorization[7:]
    user = store.authenticate_token(token)
    if user is None:
        raise HTTPException(401, "unknown token")
    return user


# ---------------------------------------------------------------- eval token
# Required contract: create a fresh user from a profile and return its MCP
# bearer token. The token works on the MCP server AND this API.

class EvalProfile(UserProfile):
    pass


@app.post("/api/eval/token")
def eval_token(profile: EvalProfile):
    prof = profile.model_dump(exclude_none=True)
    user = store.create_user(prof, email=f"eval-{secrets.token_hex(4)}@twiggy.local")
    # The user's static token column doubles as the bearer credential.
    return {"token": user.get("token") or store.issue_token(user["id"]), "user": user}


# ---------------------------------------------------------------- profile

@app.get("/api/me", response_model=dict)
def me(user: dict = Depends(current_user)):
    return user


@app.put("/api/me")
def update_profile(patch: dict, user: dict = Depends(current_user)):
    prof = {**user["profile"], **{k: v for k, v in patch.items() if v is not None}}
    try:
        validated = UserProfile(**prof)
    except Exception as e:
        raise HTTPException(422, str(e))
    store.update_profile(user["id"], validated.model_dump())
    return store.get_user(user["id"])


# ---------------------------------------------------------------- chat (SSE)
# Per-user, per-session agent state lives in memory. Each session owns one
# AgentSession; a new session_id (or none) starts a fresh one so multi-turn
# edits and the confirmation flow survive across requests.

_chat_sessions: dict[str, dict[str, "agent.AgentSession"]] = {}
_chat_lock = threading.Lock()


def _get_session(user: dict, session_id: Optional[str]) -> tuple[str, "agent.AgentSession"]:
    sid = session_id or f"u{user['id']}-default"
    key = f"{user['id']}:{sid}"
    with _chat_lock:
        s = _chat_sessions.setdefault(key, agent.AgentSession(user))
    return key, s


class ChatIn(BaseModel):
    message: str
    session_id: Optional[str] = None


@app.post("/api/chat")
async def chat(body: ChatIn, user: dict = Depends(current_user)):
    key, session = _get_session(user, body.session_id)

    # Bridge the synchronous agent into this async generator: every tool call is
    # pushed to the queue the instant it settles, so the UI sees tool calls
    # stream live rather than all at once after the turn.
    q: Queue = Queue()
    done = threading.Event()

    def on_event(name, args, result):
        q.put_nowait(("tool_call", {"name": name, "args": args, "result": result}))

    session.on_event = on_event

    def worker():
        result = None
        try:
            result = agent.run_agent(user, body.message, session)
            q.put_nowait(("text", result))
        except Exception as e:  # noqa: BLE001 - surface a terminal error to the client
            result = {"summary": f"Something went wrong: {e}", "error": True}
            q.put_nowait(("text", result))
        finally:
            done.set()
            q.put_nowait(("done", {
                "session_id": key.split(":", 1)[1],
                "text": result,
            }))

    threading.Thread(target=worker, daemon=True).start()

    async def stream():
        yield f"event: session\ndata: {json.dumps({'session_id': key.split(':', 1)[1]})}\n\n"
        while True:
            # Do not block the ASGI event loop while the synchronous planner
            # waits on an LLM request or the next tool call.
            kind, payload = await asyncio.to_thread(q.get)
            if kind == "tool_call":
                yield f"event: tool_call\ndata: {json.dumps(payload)}\n\n"
            elif kind == "text":
                yield f"event: text\ndata: {json.dumps(payload)}\n\n"
            else:  # done
                yield f"event: done\ndata: {json.dumps(payload)}\n\n"
                break

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ---------------------------------------------------------------- commerce

@app.get("/api/restaurants")
def restaurants(
    restaurant_id: Optional[str] = None,
    city: Optional[str] = None,
    cuisine: Optional[str] = None,
    veg_only: bool = False,
    jain: bool = False,
    max_price: Optional[int] = None,
    min_rating: Optional[float] = None,
    max_delivery_min: Optional[int] = None,
    diet: Optional[str] = None,
    limit: int = 20,
    offset: int = 0,
    spice_level: Optional[int] = None,
    spice_max: Optional[int] = None,
    headcount: Optional[int] = None,
    dish_contains: Optional[str] = None,
    user: dict = Depends(current_user),
):
    return services.search_restaurants(
        user,
        restaurant_id=restaurant_id, city=city, cuisine=cuisine, veg_only=veg_only, jain=jain,
        max_price=max_price, min_rating=min_rating,
        max_delivery_min=max_delivery_min, diet=diet, limit=limit, offset=offset,
        spice_level=spice_max if spice_max is not None else spice_level,
        headcount=headcount,
        dish_contains=dish_contains,
        exclude_allergens=(user.get("profile") or {}).get("allergens") or None,
    )


@app.get("/api/restaurants/{rid}/menu")
def menu(
    rid: str,
    diet: Optional[str] = None,
    max_price: Optional[int] = None,
    user: dict = Depends(current_user),
):
    try:
        prof = user.get("profile") or {}
        return services.get_menu(
            rid,
            diet=diet or prof.get("diet"),
            exclude_allergens=prof.get("allergens") or None,
            max_price=services.effective_max_price(prof.get("budget"), max_price),
        )
    except KeyError:
        raise HTTPException(404, f"unknown restaurant {rid}")
    except PermissionError as e:
        raise HTTPException(400, str(e))


@app.get("/api/cart")
def view_cart(user: dict = Depends(current_user)):
    return services.cart_preview(user)


class CartAddIn(BaseModel):
    dish_id: str
    qty: int = Field(default=1, ge=1, le=100)


@app.post("/api/cart/add")
def cart_add(body: CartAddIn, user: dict = Depends(current_user)):
    try:
        return services.add_to_cart(user, body.dish_id, body.qty)
    except (ValueError, KeyError, PermissionError) as e:
        raise HTTPException(400, str(e))


class CartQtyIn(BaseModel):
    dish_id: str
    qty: int = Field(ge=0, le=100)


@app.post("/api/cart/qty")
def cart_qty(body: CartQtyIn, user: dict = Depends(current_user)):
    try:
        return services.update_qty(user, body.dish_id, body.qty)
    except (ValueError, KeyError) as e:
        raise HTTPException(400, str(e))


class CartSwapIn(BaseModel):
    old_dish_id: str
    new_dish_id: str


@app.post("/api/cart/swap")
def cart_swap(body: CartSwapIn, user: dict = Depends(current_user)):
    try:
        return services.swap_dish(user, body.old_dish_id, body.new_dish_id)
    except (ValueError, KeyError, PermissionError) as e:
        raise HTTPException(400, str(e))


@app.post("/api/cart/clear")
def cart_clear(user: dict = Depends(current_user)):
    return services.clear_cart(user)


@app.post("/api/orders/preview")
def orders_preview(user: dict = Depends(current_user)):
    try:
        return services.preview_order(user)
    except (ValueError, PermissionError) as e:
        raise HTTPException(400, str(e))


class PlaceOrderIn(BaseModel):
    confirmation_id: str = Field(min_length=1)
    double_confirm: bool = False


@app.post("/api/orders")
def orders_place(body: PlaceOrderIn, user: dict = Depends(current_user)):
    try:
        return services.place_order(
            user,
            body.confirmation_id,
            double_confirm=body.double_confirm,
        )
    except (ValueError, PermissionError, KeyError) as e:
        raise HTTPException(400, str(e))


@app.get("/api/orders")
def orders_list(user: dict = Depends(current_user)):
    return store.list_orders(user["id"])


@app.get("/api/preferences")
def preferences(user: dict = Depends(current_user)):
    return services.user_preferences(user)


@app.get("/api/orders/{oid}/stream")
@app.get("/api/orders/{oid}/events")
async def orders_stream(oid: str, user: dict = Depends(current_user)):
    async def stream():
        last_state = None
        while True:
            try:
                order = services.track_order(user, oid)
            except KeyError:
                yield "event: error\ndata: {\"error\":\"order not found\"}\n\n"
                return
            state = order.get("state")
            if state != last_state:
                payload = json.dumps(order)
                yield f"event: order\ndata: {payload}\n\n"
                last_state = state
            if state in ("DELIVERED", "CANCELLED"):
                yield "event: done\ndata: {\"session_id\":null}\n\n"
                return
            await asyncio.sleep(2)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/orders/{oid}")
def orders_track(oid: str, user: dict = Depends(current_user)):
    try:
        return services.track_order(user, oid)
    except KeyError:
        raise HTTPException(404, "order not found")


@app.post("/api/orders/{oid}/advance")
def orders_advance(oid: str, user: dict = Depends(current_user)):
    try:
        return services.advance_order(user, oid)
    except (KeyError, ValueError) as e:
        raise HTTPException(400, str(e))


@app.post("/api/orders/{oid}/cancel")
def orders_cancel(oid: str, user: dict = Depends(current_user)):
    try:
        return services.cancel_order(user, oid)
    except (KeyError, ValueError) as e:
        raise HTTPException(400, str(e))


@app.get("/api/health")
def health():
    return {"ok": True, "restaurants": len(catalog.all_restaurants())}


# ------------------------------------------------------- genie web app
WEB_DIR = ROOT / "web"

@app.get("/", include_in_schema=False)
def genie_ui():
    return FileResponse(WEB_DIR / "index.html")

app.mount("/web", StaticFiles(directory=WEB_DIR), name="web")
