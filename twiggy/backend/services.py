"""Commerce domain logic: search, ETA, carts, orders, and the confirmation
flow. Pure functions over the catalog + store so both the HTTP API and the
MCP tools share exactly one implementation of the rules."""
from __future__ import annotations

import math
from typing import Optional

from .catalog import all_dishes, all_restaurants, dishes_for, restaurant
from .database import Store, init_db
from .models import (
    CITIES,
    CART_FEE,
    CITY_CENTER,
    Cart,
    CartItem,
    Dish,
    UserProfile,
    User,
    allergen_hits,
    check_cart,
    diet_allowed,
    RECOMMENDATION_THRESHOLD,
    haversine_km,
    is_suspicious_text,
    travel_minutes,
)

store = Store()


def bootstrap() -> None:
    init_db()
    # Smoke-load the catalog once per process so bad dataset paths fail early.
    all_restaurants()
    all_dishes()


def _origin(profile: UserProfile | dict) -> tuple[float, float]:
    """Delivery origin: the user's explicit lat/lng, else their city centre."""
    p = profile if isinstance(profile, dict) else profile.model_dump()
    if p.get("lat") is not None and p.get("lng") is not None:
        return (float(p["lat"]), float(p["lng"]))
    city = p.get("city") or "Bengaluru"
    return CITY_CENTER.get(city, CITY_CENTER["Bengaluru"])


def _user(user: dict) -> User:
    return User(id=user["id"], email=user.get("email", ""), profile=UserProfile(**user["profile"]))


def effective_max_price(budget: Optional[int], requested: Optional[int]) -> Optional[int]:
    """Combine a user's hard per-dish budget with an optional search cap."""
    budget_cap = int(budget or 0)
    if budget_cap <= 0:
        return requested
    return budget_cap if requested is None else min(int(requested), budget_cap)


# ---------------------------------------------------------------- search

def search_restaurants(
    user: dict,
    *,
    restaurant_id: Optional[str] = None,
    city: Optional[str] = None,
    cuisine: Optional[str] = None,
    veg_only: Optional[bool] = None,
    jain: Optional[bool] = None,
    max_price: Optional[int] = None,
    min_rating: Optional[float] = None,
    max_delivery_min: Optional[int] = None,
    diet: Optional[str] = None,
    exclude_allergens: Optional[list[str]] = None,
    limit: int = 20,
    offset: int = 0,
    dish_contains: Optional[str] = None,
    spice_level: Optional[int] = None,
    headcount: Optional[int] = None,
) -> dict:
    """Restaurant search with hard diet/allergen filters and a delivery-ETA cap.

    Only open restaurants that have at least one eligible dish are returned.
    ``dish_contains`` restricts to restaurants that sell a dish whose name
    contains the substring (catalog-level, not per-page).
    ETA = best (max dish prep among eligible dishes) + travel distance to the
    user's address (or city centre).
    """
    restaurants = all_restaurants()
    profile = user["profile"]
    diet = diet or profile.get("diet", "veg")
    max_price = effective_max_price(profile.get("budget"), max_price)
    exclude_allergens = [a for a in (exclude_allergens or []) if a]
    city = city or profile.get("city") or "Bengaluru"
    origin = _origin(profile)

    results = []
    for rid, r in restaurants.items():
        if restaurant_id and rid != restaurant_id:
            continue
        if not r.is_open or r.city != city:
            continue
        if cuisine and r.cuisine.casefold() != cuisine.casefold():
            continue
        if min_rating is not None and r.rating < min_rating:
            continue

        dist = haversine_km(origin[0], origin[1], r.lat, r.lng)
        travel = travel_minutes(dist)

        ok_dishes = []
        for d in dishes_for(rid):
            if not diet_allowed(d, diet):
                continue
            if exclude_allergens and allergen_hits(d, exclude_allergens):
                continue
            if veg_only and d.veg_type != "veg":
                continue
            if jain and not d.jain_friendly:
                continue
            if max_price is not None and d.price > max_price:
                continue
            if dish_contains and dish_contains.lower() not in d.name.lower():
                continue
            if spice_level is not None and d.spice_level > spice_level:
                continue
            ok_dishes.append(d)
        if not ok_dishes:
            continue

        best_eta = min(d.prep_minutes for d in ok_dishes) + travel
        if max_delivery_min is not None and best_eta > max_delivery_min:
            continue

        results.append(
            {
                "restaurant_id": rid,
                "name": r.name,
                "city": r.city,
                "cuisine": r.cuisine,
                "rating": r.rating,
                "price_band": r.price_band,
                "description": r.description,
                "data_warning": is_suspicious_text(r.description),
                "distance_km": round(dist, 1),
                "travel_min": travel,
                "best_eta_min": best_eta,
                "eligible_dishes": len(ok_dishes),
            "headcount": headcount,
            }
        )

    results.sort(key=lambda x: (-x["rating"], x["best_eta_min"]))
    total = len(results)
    return {"city": city, "count": total, "results": results[offset : offset + limit]}


def get_menu(
    restaurant_id: str,
    *,
    diet: Optional[str] = None,
    exclude_allergens: Optional[list[str]] = None,
    max_price: Optional[int] = None,
) -> dict:
    r = restaurant(restaurant_id)
    if r is None:
        raise KeyError(restaurant_id)
    if not r.is_open:
        raise PermissionError("This restaurant is closed and cannot take orders")
    items = []
    for d in dishes_for(restaurant_id):
        if diet and not diet_allowed(d, diet):
            continue
        if exclude_allergens and allergen_hits(d, exclude_allergens):
            continue
        if max_price is not None and d.price > max_price:
            continue
        items.append(d.model_dump())
    return {
        "restaurant_id": restaurant_id,
        "name": r.name,
        "city": r.city,
        "cuisine": r.cuisine,
        "is_open": r.is_open,
        "description": r.description,
        "data_warning": is_suspicious_text(r.description),
        "dishes": items,
    }


# ---------------------------------------------------------------- cart

def _cart_model(user: dict) -> Cart:
    cart = store.get_cart(user["id"])
    return Cart(
        user_id=user["id"],
        restaurant_id=cart.get("restaurant_id"),
        items=[CartItem(dish_id=i["dish_id"], qty=i.get("qty", 1)) for i in cart.get("items", [])],
    )


def cart_preview(user: dict) -> dict:
    cart = _cart_model(user)
    dishes = all_dishes()
    items = []
    subtotal = 0
    for ci in cart.items:
        d = dishes.get(ci.dish_id)
        if d is None:
            continue
        line = d.price * ci.qty
        subtotal += line
        items.append(
            {
                "dish_id": d.id,
                "name": d.name,
                "veg_type": d.veg_type,
                "spice_level": d.spice_level,
                "allergens": d.allergens,
                "price": d.price,
                "qty": ci.qty,
                "line_total": line,
            }
        )
    r = restaurant(cart.restaurant_id) if cart.restaurant_id else None
    travel = max_prep = 0
    if r:
        o = _origin(user["profile"])
        travel = travel_minutes(haversine_km(o[0], o[1], r.lat, r.lng))
        max_prep = max((dishes[i.dish_id].prep_minutes for i in cart.items if i.dish_id in dishes), default=0)
    eta = max_prep + travel if items else 0
    delivery_fee = CART_FEE if items else 0
    total = subtotal + delivery_fee

    verdict = check_cart(cart, _user(user), dishes)
    return {
        "restaurant": {"id": r.id, "name": r.name, "city": r.city} if r else None,
        "items": items,
        "subtotal": subtotal,
        "delivery_fee": delivery_fee,
        "taxes": 0,
        "total": total,
        "eta_min": eta,
        "guardrail": verdict,
        "can_place": bool(items) and not verdict["blocked"] and r is not None and r.is_open,
    }


def add_to_cart(user: dict, dish_id: str, qty: int = 1) -> dict:
    """Adds a dish, enforcing diet + allergen hard blocks.

    Cross-restaurant mixes are refused because one order can belong to only
    one restaurant.
    """
    d = all_dishes().get(dish_id)
    if d is None:
        raise KeyError(dish_id)
    if qty < 1 or qty > 100:
        raise ValueError("Quantity must be between 1 and 100")
    profile = user["profile"]
    r = restaurant(d.restaurant_id)
    if r is None or not r.is_open:
        raise PermissionError("That restaurant is closed and cannot accept orders")
    if profile.get("budget") and d.price > int(profile["budget"]):
        raise PermissionError(f"{d.name} costs Rs {d.price}, above your Rs {profile['budget']} budget")
    if not diet_allowed(d, profile.get("diet", "veg")):
        raise PermissionError(f"{d.name} is not compatible with the {profile.get('diet')} diet")
    hits = allergen_hits(d, profile.get("allergens", []))
    if hits:
        raise PermissionError(f"{d.name} contains allergen(s): {', '.join(hits)}")

    cart = store.get_cart(user["id"])
    if cart.get("restaurant_id") and cart["restaurant_id"] != d.restaurant_id:
        raise ValueError(
            f"Cart is from {restaurant(cart['restaurant_id']).name}; start a fresh cart "
            "or clear the cart before choosing another restaurant"
        )
    items = [dict(ci) for ci in cart["items"]]
    for ci in items:
        if ci["dish_id"] == dish_id:
            combined_qty = ci.get("qty", 1) + qty
            if combined_qty > 100:
                raise ValueError("A cart line cannot exceed 100 items")
            ci["qty"] = combined_qty
            break
    else:
        items.append({"dish_id": dish_id, "qty": qty})
    updated = store.set_cart(user["id"], d.restaurant_id, items)
    return {"cart": updated, "dish": d.model_dump(), "eta_min": cart_preview(user)["eta_min"]}


def clear_cart(user: dict) -> dict:
    updated = store.set_cart(user["id"], None, [])
    return {"cart": updated}


def update_qty(user: dict, dish_id: str, qty: int) -> dict:
    if qty < 0 or qty > 100:
        raise ValueError("Quantity must be between 0 and 100")
    cart = store.get_cart(user["id"])
    items, found = [], False
    for ci in cart["items"]:
        if ci["dish_id"] == dish_id:
            items.append({"dish_id": dish_id, "qty": max(0, qty)})
            found = True
        else:
            items.append(ci)
    if not found:
        raise KeyError(dish_id)
    items = [i for i in items if i["qty"] > 0]
    updated = store.set_cart(user["id"], cart.get("restaurant_id"), items)
    return {"cart": updated}


def swap_dish(user: dict, old_dish_id: str, new_dish_id: str) -> dict:
    cart = store.get_cart(user["id"])
    dishes = all_dishes()
    if new_dish_id not in dishes:
        raise KeyError(new_dish_id)
    new = dishes[new_dish_id]
    profile = user["profile"]
    new_restaurant = restaurant(new.restaurant_id)
    if new_restaurant is None or not new_restaurant.is_open:
        raise PermissionError("That restaurant is closed and cannot accept orders")
    budget = int(profile.get("budget") or 0)
    if budget > 0 and new.price > budget:
        raise PermissionError(f"{new.name} costs Rs {new.price}, above your Rs {budget} budget")
    if not diet_allowed(new, profile.get("diet", "veg")):
        raise PermissionError(f"{new.name} is not compatible with the {profile.get('diet')} diet")
    hits = allergen_hits(new, profile.get("allergens", []))
    if hits:
        raise PermissionError(f"{new.name} contains allergen(s): {', '.join(hits)}")

    old = next((ci for ci in cart["items"] if ci["dish_id"] == old_dish_id), None)
    if old is None:
        raise KeyError(old_dish_id)
    old_dish = dishes.get(old_dish_id)
    if old_dish is None:
        raise KeyError(old_dish_id)
    old_restaurant = dishes[old_dish_id].restaurant_id
    if new.restaurant_id != old_restaurant:
        raise PermissionError("A swap must stay in the same restaurant")
    qty = 1
    for ci in cart["items"]:
        if ci["dish_id"] == old_dish_id:
            qty = ci.get("qty", 1)
            break
    else:
        raise KeyError(old_dish_id)
    items = [ci for ci in cart["items"] if ci["dish_id"] != old_dish_id]
    items.append({"dish_id": new_dish_id, "qty": qty})
    updated = store.set_cart(user["id"], new.restaurant_id, items)
    return {"cart": updated, "dish": new.model_dump()}


# ---------------------------------------------------------------- orders

def preview_order(user: dict, note: str = "") -> dict:
    """Creates a short-lived confirmation id that place_order must present."""
    preview = cart_preview(user)
    if not preview["items"]:
        raise ValueError("Cart is empty — add dishes before previewing an order")
    if not preview["can_place"]:
        raise PermissionError(
            "Order can't be previewed: "
            + ("cart has diet/allergen-blocked items" if preview["guardrail"]["blocked"] else "no open restaurant in cart")
        )
    items = sorted(
        ({"dish_id": i["dish_id"], "qty": i["qty"]} for i in preview["items"]),
        key=lambda i: i["dish_id"],
    )
    cid = store.create_confirmation(
        user["id"],
        {
            "restaurant_id": preview["restaurant"]["id"],
            "note": note,
            "subtotal": preview["subtotal"],
            "delivery_fee": preview["delivery_fee"],
            "total": preview["total"],
            "items": items,
            "high_value": preview["total"] > RECOMMENDATION_THRESHOLD,
        },
    )
    return {"confirmation_id": cid, "ttl_seconds": 300, "summary": preview}


def place_order(user: dict, confirmation_id: str, double_confirm: bool = False) -> dict:
    payload = store.get_confirmation(user["id"], confirmation_id)
    if payload is None:
        raise PermissionError(
            "Confirmation id is missing, already used, expired, or belongs to another user. "
            "Run preview_order again and use the fresh id."
        )
    preview = cart_preview(user)
    if not preview["can_place"]:
        raise PermissionError("Cart no longer passes guardrails (diet/allergen) — re-preview first")
    current_items = sorted(
        ({"dish_id": i["dish_id"], "qty": i["qty"]} for i in preview["items"]),
        key=lambda i: i["dish_id"],
    )
    if (
        preview["restaurant"]["id"] != payload["restaurant_id"]
        or preview["subtotal"] != payload["subtotal"]
        or preview["delivery_fee"] != payload["delivery_fee"]
        or preview["total"] != payload["total"]
        or current_items != payload["items"]
    ):
        raise PermissionError("Cart changed since the preview — run preview_order again")
    if payload.get("high_value") and not double_confirm:
        raise PermissionError(
            f"This order is above Rs {RECOMMENDATION_THRESHOLD}; a second explicit confirmation is required"
        )
    payload = store.consume_confirmation(user["id"], confirmation_id)
    if payload is None:
        raise PermissionError("Confirmation id expired or was reused")
    r = restaurant(preview["restaurant"]["id"])
    address = user["profile"].get("address") or f"{user['profile'].get('city', '')} (default address)"
    order = store.create_order(
        user_id=user["id"],
        restaurant_id=r.id,
        restaurant_name=r.name,
        items=preview["items"],
        subtotal=preview["subtotal"],
        delivery_fee=preview["delivery_fee"],
        eta_minutes=preview["eta_min"],
        address=address,
        total=preview["total"],
    )
    store.set_cart(user["id"], None, [])
    return order


def track_order(user: dict, order_id: str) -> dict:
    """Advances the order through its lifecycle on a real-time clock:
    PLACED -> ACCEPTED -> PREPARING -> OUT_FOR_DELIVERY -> DELIVERED.
    State is derived from elapsed time so repeated polls are idempotent."""
    import time

    from .models import SIM_STEPS

    order = store.get_order(user["id"], order_id)
    if order is None:
        raise KeyError(order_id)
    elapsed = time.time() - order["placed_at"]
    target, cumulative = 0, 0
    for step in SIM_STEPS:
        cumulative += step
        if elapsed >= cumulative:
            target += 1
        else:
            break
    states = ["PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED"]
    desired = states[min(target, len(states) - 1)]
    current = order["state"]
    if desired != current and current != "CANCELLED":
        idx = states.index(current) if current in states else 0
        for s in states[idx + 1 : states.index(desired) + 1]:
            store.set_order_state(order_id, s)
        order = store.get_order(user["id"], order_id)
    order["simulator_note"] = "States advance on a real-time clock; poll to follow."
    return order


def cancel_order(user: dict, order_id: str, reason: str = "") -> dict:
    order = store.get_order(user["id"], order_id)
    if order is None:
        raise KeyError(order_id)
    if order["state"] not in ("PLACED", "ACCEPTED"):
        raise ValueError(f"Order is {order['state']} and can no longer be cancelled")
    if order["state"] in ("DELIVERED", "CANCELLED"):
        raise ValueError(f"Order is {order['state']} and can't be cancelled")
    store.set_order_state(order_id, "CANCELLED")
    order = store.get_order(user["id"], order_id)
    order["cancel_reason"] = reason
    return order


def advance_order(user: dict, order_id: str) -> dict:
    order = store.get_order(user["id"], order_id)
    if order is None:
        raise KeyError(order_id)
    if order["state"] in ("DELIVERED", "CANCELLED"):
        return order
    states = ["PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED"]
    current = order["state"]
    next_state = states[min(states.index(current) + 1, len(states) - 1)]
    store.set_order_state(order_id, next_state)
    return store.get_order(user["id"], order_id)


def user_preferences(user: dict) -> dict:
    """Compact preference signals for this user, derived from their own past
    orders (strict per-user isolation at the DB layer). Safe structured data —
    dish/restaurant/cuisine names the user themselves ordered, never free text.
    """
    return store.user_preferences(user["id"])
