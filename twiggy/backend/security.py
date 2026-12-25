"""Password hashing helpers with migration support for older local databases."""
from __future__ import annotations

import hashlib
import hmac
import secrets

ITERATIONS = 310_000
LEGACY_SALT = b"twiggy-genie-v1"
LEGACY_ITERATIONS = 120_000


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)
    return f"pbkdf2_sha256${ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    if encoded.startswith("pbkdf2_sha256$"):
        try:
            _scheme, rounds, salt_hex, digest_hex = encoded.split("$", 3)
            actual = hashlib.pbkdf2_hmac(
                "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(rounds)
            ).hex()
        except (ValueError, TypeError):
            return False
        return hmac.compare_digest(actual, digest_hex)
    if encoded.startswith("pbkdf2$"):
        expected = encoded.split("$", 1)[1]
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), LEGACY_SALT, LEGACY_ITERATIONS
        ).hex()
        return hmac.compare_digest(actual, expected)
    # Older development databases used an unsalted SHA-256 digest.
    return hmac.compare_digest(hashlib.sha256(password.encode("utf-8")).hexdigest(), encoded)


def needs_upgrade(encoded: str) -> bool:
    return not encoded.startswith("pbkdf2_sha256$")
