"""Loads the Twiggy dataset (restaurants + dishes) into in-memory indexes.

The catalogue is immutable seed data — all mutable state (users, carts,
orders) lives in SQLite. Restaurant description text is kept verbatim but is
always surfaced through fields that the agent treats as data only.
"""
from __future__ import annotations

import json
from functools import lru_cache
from typing import Optional

from .config import DATASET_DIR
from .models import Dish, Restaurant


@lru_cache(maxsize=1)
def load_catalog() -> tuple[dict[str, Restaurant], dict[str, Dish], dict[str, list[str]]]:
    """Returns (restaurants by id, dishes by id, dish ids by restaurant id)."""
    with open(f"{DATASET_DIR}/restaurants.json", encoding="utf-8") as f:
        restaurants = {r["id"]: Restaurant(**r) for r in json.load(f)}
    with open(f"{DATASET_DIR}/dishes.json", encoding="utf-8") as f:
        dishes = {d["id"]: Dish(**d) for d in json.load(f)}
    by_restaurant: dict[str, list[str]] = {}
    for d in dishes.values():
        by_restaurant.setdefault(d.restaurant_id, []).append(d.id)

    if len(restaurants) != 120:
        raise RuntimeError(f"Dataset contract: expected 120 restaurants, found {len(restaurants)}")
    if len(dishes) != 3000:
        raise RuntimeError(f"Dataset contract: expected 3000 dishes, found {len(dishes)}")
    if set(by_restaurant) != set(restaurants):
        raise RuntimeError("Dataset contract: dishes reference unknown restaurants")
    bad_counts = {rid: len(ids) for rid, ids in by_restaurant.items() if len(ids) != 25}
    if bad_counts:
        raise RuntimeError(f"Dataset contract: restaurants not containing 25 dishes: {bad_counts}")
    return restaurants, dishes, by_restaurant


def all_restaurants() -> dict[str, Restaurant]:
    return load_catalog()[0]


def all_dishes() -> dict[str, Dish]:
    return load_catalog()[1]


def dishes_for(restaurant_id: str) -> list[Dish]:
    restaurants, dishes, by_r = load_catalog()
    return [dishes[i] for i in by_r.get(restaurant_id, [])]


def restaurant(restaurant_id: str) -> Optional[Restaurant]:
    return all_restaurants().get(restaurant_id)


def dish(dish_id: str) -> Optional[Dish]:
    return all_dishes().get(dish_id)
