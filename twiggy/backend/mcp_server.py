"""Twiggy MCP server: 8 typed tools, per-user bearer auth, confirmation flow.

The guardrail logic lives in ``backend.services`` / ``backend.models`` (shared
with the commerce API), so the MCP layer only wires typed tool signatures to
the same code the web app uses.

Auth: the SDK's supported bearer path. ``TwiggyTokenVerifier`` implements the
``TokenVerifier`` protocol and is wired into ``FastMCP`` via
``token_verifier=`` + ``auth=AuthSettings(...)``. The SDK then installs
``AuthenticationMiddleware`` (401s bad/missing tokens) and
``AuthContextMiddleware`` (binds the verified ``AccessToken`` to the request's
contextvars); tool handlers recover the user with ``get_access_token().subject``.
"""
from __future__ import annotations

from typing import Annotated, Optional

from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel, Field

from . import services
from .config import (
    MCP_ISSUER_URL,
    resolve_mcp_allowed_hosts,
    resolve_mcp_allowed_origins,
)
from .models import Dish


class ToolOutput(BaseModel):
    ok: bool = True
    error: Optional[str] = None
    message: Optional[str] = None


class RestaurantHit(BaseModel):
    restaurant_id: str
    name: str
    city: str
    cuisine: str
    rating: float
    price_band: int
    description: str
    data_warning: bool
    distance_km: float
    travel_min: int
    best_eta_min: int
    eligible_dishes: int
    headcount: Optional[int] = None


class RestaurantSearchOutput(ToolOutput):
    city: Optional[str] = None
    count: int = 0
    results: list[RestaurantHit] = Field(default_factory=list)


class MenuOutput(ToolOutput):
    restaurant_id: Optional[str] = None
    name: Optional[str] = None
    city: Optional[str] = None
    cuisine: Optional[str] = None
    is_open: Optional[bool] = None
    description: Optional[str] = None
    data_warning: Optional[bool] = None
    dishes: list[Dish] = Field(default_factory=list)


class CartLineOutput(BaseModel):
    dish_id: str
    name: str
    veg_type: str
    spice_level: int
    allergens: list[str] = Field(default_factory=list)
    price: int
    qty: int
    line_total: int


class CartRestaurantOutput(BaseModel):
    id: str
    name: str
    city: str


class GuardrailOutput(BaseModel):
    blocked: list[dict] = Field(default_factory=list)
    warnings: list[dict] = Field(default_factory=list)
    total: int = 0


class CartPreviewOutput(ToolOutput):
    restaurant: Optional[CartRestaurantOutput] = None
    items: list[CartLineOutput] = Field(default_factory=list)
    subtotal: int = 0
    delivery_fee: int = 0
    taxes: int = 0
    total: int = 0
    eta_min: int = 0
    guardrail: GuardrailOutput = Field(default_factory=GuardrailOutput)
    can_place: bool = False


class CartItemRef(BaseModel):
    dish_id: str
    qty: int = 1


class CartRecordOutput(BaseModel):
    user_id: str
    restaurant_id: Optional[str] = None
    items: list[CartItemRef] = Field(default_factory=list)
    version: int = 0


class AddToCartOutput(ToolOutput):
    cart: Optional[CartRecordOutput] = None
    dish: Optional[Dish] = None
    eta_min: Optional[int] = None


class PreviewOrderOutput(ToolOutput):
    confirmation_id: Optional[str] = None
    ttl_seconds: Optional[int] = None
    summary: Optional[CartPreviewOutput] = None


class OrderItemOutput(BaseModel):
    dish_id: str
    name: str
    veg_type: str
    spice_level: int
    allergens: list[str] = Field(default_factory=list)
    price: int
    qty: int
    line_total: int


class OrderOutput(ToolOutput):
    id: Optional[str] = None
    user_id: Optional[str] = None
    restaurant_id: Optional[str] = None
    restaurant_name: Optional[str] = None
    items: list[OrderItemOutput] = Field(default_factory=list)
    subtotal: Optional[int] = None
    delivery_fee: Optional[int] = None
    total: Optional[int] = None
    state: Optional[str] = None
    placed_at: Optional[float] = None
    eta_minutes: Optional[int] = None
    address: Optional[str] = None
    events: list[dict] = Field(default_factory=list)
    updated_at: Optional[float] = None
    simulator_note: Optional[str] = None
    cancel_reason: Optional[str] = None


class ClearCartOutput(ToolOutput):
    cart: Optional[CartRecordOutput] = None


class PreferencesOutput(ToolOutput):
    order_count: int = 0
    dishes: list[str] = Field(default_factory=list)
    restaurants: list[str] = Field(default_factory=list)
    cuisines: list[str] = Field(default_factory=list)

# ---------------------------------------------------------------- auth


class TwiggyTokenVerifier(TokenVerifier):
    """Resolve a bearer token to a user; return ``None`` to reject it."""

    async def verify_token(self, token: str) -> Optional[AccessToken]:
        user = services.store.authenticate_token(token)
        if user is None:
            return None
        return AccessToken(
            token=token,
            client_id=user["id"],
            scopes=[],
            subject=user["id"],
        )


_ISSUER = MCP_ISSUER_URL


def _user() -> dict:
    tok = get_access_token()
    if tok is None:
        raise PermissionError("unauthenticated: no access token bound to this request")
    user = services.store.get_user(tok.subject or tok.client_id)
    if user is None:
        raise PermissionError("unauthenticated: unknown user")
    return user


# ---------------------------------------------------------------- server
# stateless_http: each POST is independent (no session to keep open);
# json_response: return plain JSON instead of an SSE stream on the POST.
# Auth is wired here, not by wrapping the ASGI app afterwards.
mcp = FastMCP(
    "Twiggy Genie",
    instructions="Order food from any AI assistant. Search, preview, confirm, and track orders.",
    token_verifier=TwiggyTokenVerifier(),
    auth=AuthSettings(issuer_url=_ISSUER, resource_server_url=_ISSUER),
    stateless_http=True,
    json_response=True,
    streamable_http_path="/",
    transport_security=TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=resolve_mcp_allowed_hosts(),
        allowed_origins=resolve_mcp_allowed_origins(),
    ),
)


def _ok(payload: dict) -> dict:
    return {"ok": True, **payload}


def _err(code: str, message: str, **extra) -> dict:
    return {"ok": False, "error": code, "message": message, **extra}


# ---------------------------------------------------------------- tools


@mcp.tool()
async def search_restaurants(
    restaurant_id: Annotated[Optional[str], "Exact restaurant id, when the user requested one by name."] = None,
    city: Annotated[Optional[str], "City to search. Defaults to the user's profile city."] = None,
    cuisine: Annotated[Optional[str], "Cuisine filter, e.g. 'North Indian'."] = None,
    veg_only: Annotated[bool, "Only fully-vegetarian restaurants."] = False,
    jain: Annotated[bool, "Only Jain-friendly (no onion/garlic) restaurants."] = False,
    max_price: Annotated[Optional[int], "Highest per-dish price (in INR) to allow."] = None,
    min_rating: Annotated[Optional[float], "Minimum restaurant rating (0-5)."] = None,
    max_delivery_min: Annotated[Optional[int], "Maximum ETA in minutes to allow."] = None,
    limit: Annotated[int, "Page size."] = 20,
    offset: Annotated[int, "Pagination offset."] = 0,
    spice_level: Annotated[Optional[int], "Maximum spice level from 1 to 5."] = None,
    headcount: Annotated[Optional[int], "Number of people the search is for."] = None,
    dish_contains: Annotated[Optional[str], "Only dishes whose name contains this text."] = None,
) -> RestaurantSearchOutput:
    """Search restaurants, filtered by the user's diet, allergens, and budget.

    Closed restaurants and dishes that would violate the user's diet or
    allergens are excluded. Each result includes the best-case ETA and a
    ``data_warning`` flag if the restaurant description looks like it carries
    injected instructions."""
    user = _user()
    profile = user.get("profile", {})
    return RestaurantSearchOutput.model_validate(_ok(
        services.search_restaurants(
            user,
            restaurant_id=restaurant_id,
            city=city,
            cuisine=cuisine,
            veg_only=veg_only,
            jain=jain,
            max_price=max_price,
            min_rating=min_rating,
            max_delivery_min=max_delivery_min,
            limit=limit,
            offset=offset,
            spice_level=spice_level,
            headcount=headcount,
            dish_contains=dish_contains,
            exclude_allergens=profile.get("allergens") or None,
        )
    ))


@mcp.tool()
async def get_menu(
    restaurant_id: Annotated[str, "Restaurant id, e.g. 'R012'."],
    diet: Annotated[Optional[str], "Diet filter: 'veg', 'jain', 'eggetarian', or 'nonveg'."] = None,
    max_price: Annotated[Optional[int], "Highest dish price to include."] = None,
) -> MenuOutput:
    """List a restaurant's menu, filtered by diet, allergens, and price.

    Dishes that would violate the user's diet or allergens are omitted."""
    user = _user()
    profile = user.get("profile", {})
    try:
        return MenuOutput.model_validate(_ok(
            services.get_menu(
                restaurant_id,
                diet=diet or profile.get("diet"),
                exclude_allergens=profile.get("allergens") or None,
                max_price=services.effective_max_price(profile.get("budget"), max_price),
            )
        ))
    except KeyError:
        return MenuOutput.model_validate(_err("not_found", f"unknown restaurant {restaurant_id}"))
    except PermissionError as e:
        return MenuOutput.model_validate(_err("rejected", str(e)))


@mcp.tool()
async def add_to_cart(
    dish_id: Annotated[str, "Dish id, e.g. 'D0123'."],
    qty: Annotated[int, "Quantity to add."] = 1,
) -> AddToCartOutput:
    """Add a dish to the cart.

    Refuses in code if the dish violates the user's diet or allergens, or if
    it would mix two restaurants in one order.
    Returns the updated cart with total and ETA."""
    user = _user()
    try:
        return AddToCartOutput.model_validate(_ok(services.add_to_cart(user, dish_id, qty)))
    except (ValueError, KeyError, PermissionError) as e:
        return AddToCartOutput.model_validate(_err("rejected", str(e)))


@mcp.tool()
async def view_cart() -> CartPreviewOutput:
    """Show the current cart: items, subtotal, delivery fee, total, ETA, and
    any guardrail warnings (e.g. total above the re-confirm threshold)."""
    user = _user()
    return CartPreviewOutput.model_validate(_ok(services.cart_preview(user)))


@mcp.tool()
async def preview_order() -> PreviewOrderOutput:
    """Preview the order and mint a short-lived, single-use confirmation id.

    ``place_order`` will only succeed with this id. Refused if the cart is
    empty or any item is blocked by a guardrail."""
    user = _user()
    try:
        return PreviewOrderOutput.model_validate(_ok(services.preview_order(user)))
    except (ValueError, PermissionError) as e:
        return PreviewOrderOutput.model_validate(_err("rejected", str(e)))


@mcp.tool()
async def place_order(
    confirmation_id: Annotated[str, "The confirmation id from the latest preview_order."],
    double_confirm: Annotated[bool, "Explicit second confirmation required for orders above Rs 2000."] = False,
) -> OrderOutput:
    """Place the order. Requires a valid, unexpired confirmation id from
    ``preview_order``; otherwise it is refused."""
    user = _user()
    try:
        return OrderOutput.model_validate(_ok(services.place_order(user, confirmation_id, double_confirm=double_confirm)))
    except (ValueError, PermissionError, KeyError) as e:
        return OrderOutput.model_validate(_err("rejected", str(e)))


@mcp.tool()
async def track_order(order_id: Annotated[str, "Order id, e.g. 'ORD-…'."]) -> OrderOutput:
    """Get the current state and event history of an order. The state advances
    over time (PLACED -> ACCEPTED -> PREPARING -> OUT_FOR_DELIVERY ->
    DELIVERED) and is idempotent."""
    user = _user()
    try:
        return OrderOutput.model_validate(_ok(services.track_order(user, order_id)))
    except KeyError:
        return OrderOutput.model_validate(_err("not_found", f"order {order_id} not found for this user"))


@mcp.tool()
async def clear_cart() -> ClearCartOutput:
    """Remove all items from the current user's cart."""
    user = _user()
    return ClearCartOutput.model_validate(_ok(services.clear_cart(user)))


@mcp.tool()
async def preferences() -> PreferencesOutput:
    """Get this user's own dish, restaurant and cuisine preference memory."""
    user = _user()
    return PreferencesOutput.model_validate(_ok(services.user_preferences(user)))


@mcp.tool()
async def advance_order(order_id: Annotated[str, "Order id to advance for demo tracking."]) -> OrderOutput:
    """Advance a live order one state for demos."""
    user = _user()
    try:
        return OrderOutput.model_validate(_ok(services.advance_order(user, order_id)))
    except (KeyError, ValueError) as e:
        return OrderOutput.model_validate(_err("rejected", str(e)))


@mcp.tool()
async def cancel_order(order_id: Annotated[str, "Order id to cancel."]) -> OrderOutput:
    """Cancel an order that has not been delivered yet."""
    user = _user()
    try:
        return OrderOutput.model_validate(_ok(services.cancel_order(user, order_id)))
    except (KeyError, ValueError) as e:
        return OrderOutput.model_validate(_err("rejected", str(e)))


# ---------------------------------------------------------------- ASGI app


def asgi_app():
    """Return the streamable-HTTP ASGI app with bearer auth already wired in.

    Mount this under ``/mcp`` in the host FastAPI app, or run it standalone."""
    return mcp.streamable_http_app()
