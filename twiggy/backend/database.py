"""SQLite-local and PostgreSQL-hosted persistence for Twiggy Genie."""
from __future__ import annotations

import json
import secrets
import sqlite3
from contextlib import contextmanager
from typing import Any, Iterator, Optional

from . import config
from .models import CONFIRMATION_TTL_SECONDS, new_confirmation_id, new_order_id, utcnow

class _Connection:
    """Small DB-API compatibility layer for the app's shared SQL.

    Application queries use SQLite's ``?`` parameter style. Psycopg uses
    ``%s``; the SQL in this module contains no literal question marks, so the
    conversion is safe for these statements.
    """

    def __init__(self, connection: Any, dialect: str):
        self._connection = connection
        self._dialect = dialect

    def execute(self, query: str, params: tuple = ()):
        if self._dialect == "postgres":
            query = query.replace("?", "%s")
        return self._connection.execute(query, params)

    def commit(self) -> None:
        self._connection.commit()

    def rollback(self) -> None:
        self._connection.rollback()

    def close(self) -> None:
        self._connection.close()


@contextmanager
def get_db() -> Iterator[_Connection]:
    """One connection per call. Short-lived; safe to nest (each nested call
    gets its own connection). ``DATABASE_URL`` selects hosted PostgreSQL;
    otherwise the local SQLite database is used."""
    if config.DATABASE_URL:
        import psycopg
        from psycopg.rows import dict_row

        raw_conn = psycopg.connect(config.DATABASE_URL, row_factory=dict_row)
        conn = _Connection(raw_conn, "postgres")
    else:
        raw_conn = sqlite3.connect(config.DB_PATH, check_same_thread=False)
        raw_conn.row_factory = sqlite3.Row
        conn = _Connection(raw_conn, "sqlite")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    if not config.DATABASE_URL:
        from pathlib import Path

        Path(config.DB_PATH).parent.mkdir(parents=True, exist_ok=True)

    schema = """
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            token TEXT UNIQUE,
            profile TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS carts (
            user_id TEXT PRIMARY KEY,
            restaurant_id TEXT,
            items TEXT NOT NULL DEFAULT '[]',
            version INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS orders (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            restaurant_id TEXT NOT NULL,
            restaurant_name TEXT NOT NULL,
            items TEXT NOT NULL,
            subtotal INTEGER NOT NULL,
            delivery_fee INTEGER NOT NULL,
            total INTEGER NOT NULL,
            state TEXT NOT NULL,
            placed_at DOUBLE PRECISION NOT NULL,
            eta_minutes INTEGER NOT NULL,
            address TEXT NOT NULL DEFAULT '',
            events TEXT NOT NULL DEFAULT '[]',
            updated_at DOUBLE PRECISION NOT NULL
        );
        CREATE TABLE IF NOT EXISTS confirmations (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            payload TEXT NOT NULL,
            created_at DOUBLE PRECISION NOT NULL,
            expires_at DOUBLE PRECISION NOT NULL,
            used INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS auth_tokens (
            token TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            created_at DOUBLE PRECISION NOT NULL
        );
        """
    with get_db() as conn:
        for statement in schema.split(";"):
            if statement.strip():
                conn.execute(statement)


def _row_to_user(row: Any) -> dict:
    d = dict(row)
    d["profile"] = json.loads(d.pop("profile"))
    d.pop("password_hash", None)
    return d


class Store:
    """All persistence operations. Every method takes a user id where
    relevant so per-user isolation is enforced at the data layer too."""

    # ---- users / auth ------------------------------------------------

    def create_user(self, profile: dict, email: Optional[str] = None,
                    token: Optional[str] = None, password_hash: Optional[str] = None) -> dict:
        from uuid import uuid4
        user_id = f"U{uuid4().hex[:10]}"
        tok = token or secrets.token_urlsafe(24)
        with get_db() as db:
            db.execute(
                "INSERT INTO users (id, email, password_hash, token, profile) VALUES (?,?,?,?,?)",
                (user_id, email or f"{user_id}@twiggy.local", password_hash or "eval", tok, json.dumps(profile)),
            )
            db.execute("INSERT INTO carts (user_id, items) VALUES (?, '[]')", (user_id,))
        return {
            "id": user_id,
            "email": email or f"{user_id}@twiggy.local",
            "profile": profile,
            "token": tok,
        }

    def get_user(self, user_id: str) -> Optional[dict]:
        with get_db() as db:
            row = db.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
        return _row_to_user(row) if row else None

    def authenticate_password(self, email: str, password_hash: str) -> Optional[dict]:
        normalized = email.strip().lower()
        with get_db() as db:
            row = db.execute(
                "SELECT * FROM users WHERE lower(trim(email))=?",
                (normalized,),
            ).fetchone()
            if not row:
                return None
            stored = row["password_hash"]
            if password_hash == stored:
                return _row_to_user(row)
            return None

    def authenticate_password_migrating(self, email: str, password: str) -> Optional[dict]:
        from .security import hash_password, needs_upgrade, verify_password

        normalized = email.strip().lower()
        with get_db() as db:
            row = db.execute(
                "SELECT * FROM users WHERE lower(trim(email))=?",
                (normalized,),
            ).fetchone()
            if not row:
                return None
            stored = row["password_hash"]
            if not verify_password(password, stored):
                return None
            if needs_upgrade(stored):
                db.execute(
                    "UPDATE users SET password_hash=? WHERE id=?",
                    (hash_password(password), row["id"]),
                )
            return _row_to_user(row)

    def change_password(self, user_id: str, current_password: str, new_password_hash: str) -> bool:
        from .security import verify_password

        with get_db() as db:
            row = db.execute(
                "SELECT password_hash FROM users WHERE id=?", (user_id,)
            ).fetchone()
            if row is None or not verify_password(current_password, row["password_hash"]):
                return False
            db.execute(
                "UPDATE users SET password_hash=? WHERE id=?", (new_password_hash, user_id)
            )
        return True

    def reset_password(self, email: str, password_hash: str) -> Optional[dict]:
        normalized = email.strip().lower()
        with get_db() as db:
            row = db.execute(
                "SELECT id, password_hash FROM users WHERE lower(trim(email))=?", (normalized,)
            ).fetchone()
            if not row:
                return None
            db.execute("UPDATE users SET password_hash=? WHERE id=?", (password_hash, row["id"]))
        return self.get_user(row["id"])

    def authenticate_token(self, token: str) -> Optional[dict]:
        """Bearer token -> user. Checks session tokens first, then the
        user's static token column (used by the eval flow)."""
        with get_db() as db:
            row = db.execute("SELECT user_id FROM auth_tokens WHERE token=?", (token,)).fetchone()
            if row:
                uid = row["user_id"]
            else:
                row = db.execute("SELECT id FROM users WHERE token=?", (token,)).fetchone()
                uid = row["id"] if row else None
            if not uid:
                return None
            return self.get_user(uid)

    def issue_token(self, user_id: str) -> str:
        tok = secrets.token_urlsafe(24)
        with get_db() as db:
            db.execute(
                "INSERT INTO auth_tokens (token, user_id, created_at) VALUES (?,?,?)",
                (tok, user_id, utcnow()),
            )
        return tok

    def rotate_user_token(self, user_id: str) -> str:
        """Revoke all API bearer tokens for an account and issue a fresh one."""
        tok = secrets.token_urlsafe(24)
        with get_db() as db:
            db.execute("DELETE FROM auth_tokens WHERE user_id=?", (user_id,))
            db.execute("UPDATE users SET token=? WHERE id=?", (tok, user_id))
        return tok

    def update_profile(self, user_id: str, profile: dict) -> None:
        with get_db() as db:
            db.execute("UPDATE users SET profile=? WHERE id=?", (json.dumps(profile), user_id))

    # ---- carts --------------------------------------------------------

    def get_cart(self, user_id: str) -> dict:
        with get_db() as db:
            row = db.execute(
                "SELECT restaurant_id, items, version FROM carts WHERE user_id=?", (user_id,)
            ).fetchone()
        if row is None:
            return {"user_id": user_id, "restaurant_id": None, "items": [], "version": 0}
        return {
            "user_id": user_id,
            "restaurant_id": row["restaurant_id"],
            "items": json.loads(row["items"]),
            "version": row["version"],
        }

    def set_cart(self, user_id: str, restaurant_id: Optional[str], items: list[dict]) -> dict:
        with get_db() as db:
            cur = db.execute(
                """INSERT INTO carts (user_id, restaurant_id, items, version)
                   VALUES (?,?,?,1)
                   ON CONFLICT(user_id) DO UPDATE SET restaurant_id=excluded.restaurant_id,
                   items=excluded.items, version=carts.version+1""",
                (user_id, restaurant_id, json.dumps(items)),
            )
            version = (
                db.execute("SELECT version FROM carts WHERE user_id=?", (user_id,)).fetchone() or {"version": 1}
            )["version"]
        return {"user_id": user_id, "restaurant_id": restaurant_id, "items": items, "version": version}

    # ---- orders -------------------------------------------------------

    def create_order(self, user_id: str, restaurant_id: str, restaurant_name: str,
                     items: list[dict], subtotal: int, delivery_fee: int,
                     eta_minutes: int, address: str, total: int) -> dict:
        oid = new_order_id()
        now = utcnow()
        rec = {
            "id": oid, "user_id": user_id, "restaurant_id": restaurant_id,
            "restaurant_name": restaurant_name, "items": items, "subtotal": subtotal,
            "delivery_fee": delivery_fee, "total": total, "state": "PLACED",
            "placed_at": now, "eta_minutes": eta_minutes, "address": address,
            "events": [{"state": "PLACED", "at": now}], "updated_at": now,
        }
        with get_db() as db:
            db.execute(
                """INSERT INTO orders (id, user_id, restaurant_id, restaurant_name, items,
                   subtotal, delivery_fee, total, state, placed_at, eta_minutes, address, events, updated_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (rec["id"], rec["user_id"], rec["restaurant_id"], rec["restaurant_name"],
                 json.dumps(rec["items"]), rec["subtotal"], rec["delivery_fee"], rec["total"],
                 rec["state"], rec["placed_at"], rec["eta_minutes"], rec["address"],
                 json.dumps(rec["events"]), rec["updated_at"]),
            )
        return rec

    def get_order(self, user_id: str, order_id: str) -> Optional[dict]:
        with get_db() as db:
            row = db.execute(
                "SELECT * FROM orders WHERE id=? AND user_id=?", (order_id, user_id)
            ).fetchone()
        return dict(row) | {"items": json.loads(row["items"]), "events": json.loads(row["events"])} if row else None

    def list_orders(self, user_id: str) -> list[dict]:
        with get_db() as db:
            rows = db.execute(
                "SELECT * FROM orders WHERE user_id=? ORDER BY placed_at DESC", (user_id,)
            ).fetchall()
        out = []
        for row in rows:
            out.append(
                dict(row) | {"items": json.loads(row["items"]), "events": json.loads(row["events"])}
            )
        return out

    def user_preferences(self, user_id: str, top: int = 5) -> dict:
        """Aggregate the user's own past (non-cancelled) orders into compact
        preference signals: top dish names, top restaurants, top cuisines.

        Per-user isolation: the query is scoped to ``user_id`` only, so this
        never leaks another user's history.
        """
        from collections import Counter

        with get_db() as db:
            rows = db.execute(
                """SELECT restaurant_id, restaurant_name, items, state FROM orders
                   WHERE user_id=? AND state!='CANCELLED'""",
                (user_id,),
            ).fetchall()
        if not rows:
            return {"order_count": 0}
        dish_c = Counter()
        rest_c = Counter()
        rest_ids = {}
        for row in rows:
            items = json.loads(row["items"])
            for it in items:
                if isinstance(it, dict) and it.get("name"):
                    dish_c[it["name"]] += 1
            rest_c[row["restaurant_name"]] += 1
            rest_ids[row["restaurant_name"]] = row["restaurant_id"]
        cuisines = Counter()
        try:
            from .catalog import all_restaurants

            rmap = all_restaurants()
            for _name, _count in rest_c.items():
                rid = rest_ids.get(_name)
                r = rmap.get(rid) if rid else None
                if r and r.cuisine:
                    cuisines[r.cuisine] += _count
        except Exception:
            pass
        return {
            "order_count": len(rows),
            "dishes": [n for n, _ in dish_c.most_common(top)],
            "restaurants": [n for n, _ in rest_c.most_common(3)],
            "cuisines": [n for n, _ in cuisines.most_common(3)],
        }

    def set_order_state(self, order_id: str, state: str) -> None:
        with get_db() as db:
            row = db.execute("SELECT events, state FROM orders WHERE id=?", (order_id,)).fetchone()
            events = json.loads(row["events"]) if row else []
            events.append({"state": state, "at": utcnow()})
            db.execute(
                "UPDATE orders SET state=?, events=?, updated_at=? WHERE id=?",
                (state, json.dumps(events), utcnow(), order_id),
            )

    # ---- confirmations ------------------------------------------------

    def create_confirmation(self, user_id: str, payload: dict) -> str:
        cid = new_confirmation_id()
        now = utcnow()
        with get_db() as db:
            db.execute(
                "INSERT INTO confirmations (id, user_id, payload, created_at, expires_at) VALUES (?,?,?,?,?)",
                (cid, user_id, json.dumps(payload), now, now + CONFIRMATION_TTL_SECONDS),
            )
        return cid

    def get_confirmation(self, user_id: str, cid: str) -> Optional[dict]:
        with get_db() as db:
            row = db.execute("SELECT * FROM confirmations WHERE id=? AND user_id=?", (cid, user_id)).fetchone()
        if not row or row["used"] or utcnow() > row["expires_at"]:
            return None
        return json.loads(row["payload"])

    def consume_confirmation(self, user_id: str, cid: str) -> Optional[dict]:
        """Atomically return and consume a live confirmation, or return None.

        The conditional UPDATE is the single-use boundary. Concurrent callers
        cannot both observe an unused row and place duplicate orders.
        """
        with get_db() as db:
            now = utcnow()
            changed = db.execute(
                """UPDATE confirmations SET used=1
                   WHERE id=? AND user_id=? AND used=0 AND expires_at>=?""",
                (cid, user_id, now),
            )
            if changed.rowcount != 1:
                return None
            row = db.execute(
                "SELECT payload FROM confirmations WHERE id=? AND user_id=?", (cid, user_id)
            ).fetchone()
            if row is None:
                return None
        return json.loads(row["payload"])

    def delete_confirmation(self, user_id: str, cid: str) -> None:
        with get_db() as db:
            db.execute("DELETE FROM confirmations WHERE id=? AND user_id=?", (cid, user_id))
