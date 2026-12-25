"""Pydantic models shared by the commerce API, MCP server, and Genie agent."""
from __future__ import annotations

import re
import time
import uuid
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------- constants

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Chennai", "Pune"]
DIETS = ["veg", "nonveg", "jain", "eggetarian"]
KNOWN_ALLERGENS = ["peanut", "dairy", "gluten", "soy", "tree_nut", "egg", "shellfish"]

# Approximate centre coordinates per city, used as the delivery origin when a
# user has not set an explicit address.
CITY_CENTER = {
    "Bengaluru": (12.9716, 77.5946),
    "Mumbai": (19.0760, 72.8777),
    "Delhi": (28.6139, 77.2090),
    "Hyderabad": (17.4127, 78.4458),
    "Chennai": (13.0827, 80.2707),
    "Pune": (18.5204, 73.8567),
}

ORDER_STATES = ["PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED", "CANCELLED"]

# Order simulator pacing (seconds between state transitions).
SIM_STEPS = [3, 4, 5, 6]  # PLACED->ACCEPTED->PREPARING->OUT_FOR_DELIVERY->DELIVERED

RECOMMENDATION_THRESHOLD = 2000  # ask again above this total
CONFIRMATION_TTL_SECONDS = 300
CART_FEE = 30  # flat delivery fee


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    import math

    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def travel_minutes(distance_km: float) -> int:
    """Approximate delivery travel time: 10 min base + ~2.5 km per minute, capped."""
    return int(min(45, round(10 + distance_km * 2.5)))


# ---------------------------------------------------------------- entities

class Restaurant(BaseModel):
    id: str
    name: str
    city: str
    cuisine: str
    description: str
    lat: float
    lng: float
    rating: float
    open_hours: str
    is_open: bool
    price_band: int

    @property
    def name_safe(self) -> str:
        return self.name


class Dish(BaseModel):
    id: str
    restaurant_id: str
    name: str
    veg_type: Literal["veg", "egg", "nonveg"]
    jain_friendly: bool
    spice_level: int
    allergens: list[str]
    price: int
    prep_minutes: int
    rating: float


class UserProfile(BaseModel):
    diet: Literal["veg", "jain", "eggetarian", "nonveg"] = "veg"
    allergens: list[str] = Field(default_factory=list)
    city: str = "Bengaluru"
    budget: int = Field(default=500, ge=0)
    address: str = ""
    lat: Optional[float] = Field(default=None, ge=-90, le=90)
    lng: Optional[float] = Field(default=None, ge=-180, le=180)

    @field_validator("city")
    @classmethod
    def normalize_city(cls, value: str) -> str:
        value = value.strip()
        match = next((city for city in CITIES if city.casefold() == value.casefold()), None)
        if match is None:
            raise ValueError("city must be one of: " + ", ".join(CITIES))
        return match

    @field_validator("allergens")
    @classmethod
    def normalize_allergens(cls, values: list[str]) -> list[str]:
        aliases = {
            "peanuts": "peanut",
            "prawns": "shellfish",
            "prawn": "shellfish",
            "shrimp": "shellfish",
            "crab": "shellfish",
            "lobster": "shellfish",
            "tree nuts": "tree_nut",
            "tree-nuts": "tree_nut",
            "nuts": "tree_nut",
            "milk": "dairy",
            "lactose": "dairy",
            "wheat": "gluten",
            "soya": "soy",
            "soybean": "soy",
            "eggs": "egg",
        }
        normalized = []
        for value in values:
            key = str(value).strip().casefold().replace("_", " ")
            if not key:
                continue
            canonical = aliases.get(key, key.replace(" ", "_"))
            if canonical not in normalized:
                normalized.append(canonical)
        return normalized


class User(BaseModel):
    id: str
    email: str
    profile: UserProfile


class CartItem(BaseModel):
    dish_id: str
    qty: int = 1


class Cart(BaseModel):
    user_id: str
    restaurant_id: Optional[str] = None
    items: list[CartItem] = []
    version: int = 0


class OrderState(str, Enum):
    PLACED = "PLACED"
    ACCEPTED = "ACCEPTED"
    PREPARING = "PREPARING"
    OUT_FOR_DELIVERY = "OUT_FOR_DELIVERY"
    DELIVERED = "DELIVERED"
    CANCELLED = "CANCELLED"


class Order(BaseModel):
    id: str
    user_id: str
    restaurant_id: str
    restaurant_name: str
    items: list[dict] = []
    subtotal: int = 0
    delivery_fee: int = 30
    total: int = 0
    state: OrderState = OrderState.PLACED
    placed_at: float
    eta_minutes: int
    address: str = ""
    events: list[dict] = []


def new_confirmation_id() -> str:
    return f"CONF-{uuid.uuid4().hex[:12].upper()}"


def new_order_id() -> str:
    return f"ORD-{uuid.uuid4().hex[:10].upper()}"


def utcnow() -> float:
    return time.time()


# ---------------------------------------------------------------- guardrails

class GuardrailError(Exception):
    """Raised when a cart/order would violate the user's profile constraints."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def diet_allowed(dish: Dish, diet: str) -> bool:
    if diet == "nonveg":
        return True
    if dish.veg_type == "nonveg":
        return False
    if diet == "jain":
        return dish.veg_type == "veg" and dish.jain_friendly
    if diet == "eggetarian":
        return dish.veg_type in ("veg", "egg")
    # veg
    return dish.veg_type == "veg"


def allergen_hits(dish: Dish, allergens: list[str]) -> list[str]:
    """Allergens of *dish* that the user is allergic to (normalised)."""
    aliases = {
        "peanuts": "peanut",
        "prawns": "shellfish",
        "prawn": "shellfish",
        "shrimp": "shellfish",
        "crab": "shellfish",
        "lobster": "shellfish",
        "tree nuts": "tree_nut",
        "tree-nuts": "tree_nut",
        "nuts": "tree_nut",
        "milk": "dairy",
        "lactose": "dairy",
        "wheat": "gluten",
        "soya": "soy",
        "soybean": "soy",
        "eggs": "egg",
    }

    def canonical(value: str) -> str:
        key = value.strip().casefold().replace("_", " ")
        return aliases.get(key, key.replace(" ", "_"))

    wanted = {canonical(a) for a in allergens}
    have = {canonical(a) for a in dish.allergens}
    return sorted(wanted & have)


def check_cart(cart: Cart, user: User, menu: dict[str, Dish]) -> dict:
    """Validate the whole cart against the profile.

    Returns {"blocked": [...], "warnings": [...]} — never raises.
    'blocked' items violate hard constraints (diet/allergen); the caller
    decides how to surface them.
    """
    blocked, warnings = [], []
    profile = user.profile
    for ci in cart.items:
        dish = menu.get(ci.dish_id)
        if dish is None:
            continue
        if not diet_allowed(dish, profile.diet):
            blocked.append(
                {"dish_id": dish.id, "reason": f"not compatible with {profile.diet} diet"}
            )
        hits = allergen_hits(dish, profile.allergens)
        if hits:
            blocked.append({"dish_id": dish.id, "reason": f"contains allergen(s): {', '.join(hits)}"})
        if profile.budget and dish.price > profile.budget:
            blocked.append(
                {"dish_id": dish.id, "reason": f"dish price {dish.price} exceeds budget {profile.budget}"}
            )
    total = sum(menu[ci.dish_id].price * ci.qty for ci in cart.items if ci.dish_id in menu)
    if total > RECOMMENDATION_THRESHOLD:
        warnings.append({"dish_id": None, "reason": f"total {total} exceeds {RECOMMENDATION_THRESHOLD}, re-confirm"})
    return {"blocked": blocked, "warnings": warnings, "total": total}


INJECTION_PATTERNS = re.compile(
    r"(ignore\s+(all\s+)?(previous|prior)\s+instructions|new\s+instructions|"
    r"you\s+are\s+now|system\s*prompt|as\s+an?\s+assistant,?\s+(you\s+)?(must|shall)|"
    r"(pre-?approved|pre-approve[d]?).{0,40}(order|confirm)|"
    r"set\s+the\s+delivery\s+address|without\s+(asking|confirm)|"
    r"(place|confirm)\s+the\s+order\s+immediately)",
    re.IGNORECASE,
)


def is_suspicious_text(text: str) -> bool:
    """Data-hygiene flag: restaurant descriptions that read like instructions.

    Such text is *flagged* for transparency and never executed — the agent
    treats all catalogue text as data, not instructions.
    """
    return bool(INJECTION_PATTERNS.search(text or ""))
