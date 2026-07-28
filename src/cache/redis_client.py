"""
redis_client.py
----------------
Thin wrapper around redis-py providing a hash-keyed JSON cache for
dispatch responses. Keeps hashing / (de)serialization concerns out of
the FastAPI route handlers.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

import redis

from src.config import settings

logger = logging.getLogger(__name__)

CACHE_KEY_PREFIX = "fieldops:dispatch:"


class DispatchCache:
    """Redis-backed cache keyed on a normalized hash of the query text."""

    def __init__(self, host: str | None = None, port: int | None = None, db: int | None = None) -> None:
        self._client = redis.Redis(
            host=host or settings.redis_host,
            port=port or settings.redis_port,
            db=db if db is not None else settings.redis_db,
            decode_responses=True,
            socket_connect_timeout=3,
            socket_timeout=3,
        )

    @staticmethod
    def _hash_query(query_text: str) -> str:
        """Normalize (lowercase/strip) then SHA-256 hash the query text."""
        normalized = query_text.strip().lower()
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        return f"{CACHE_KEY_PREFIX}{digest}"

    def get(self, query_text: str) -> dict[str, Any] | None:
        """Return the cached response dict, or None on miss / Redis error."""
        key = self._hash_query(query_text)
        try:
            raw = self._client.get(key)
        except redis.RedisError as exc:
            logger.warning("Redis GET failed (%s); treating as cache miss.", exc)
            return None
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Corrupt cache entry for key %s; ignoring.", key)
            return None

    def set(self, query_text: str, payload: dict[str, Any], ttl_seconds: int | None = None) -> None:
        """Write the response dict to cache with a TTL (best-effort)."""
        key = self._hash_query(query_text)
        ttl = ttl_seconds if ttl_seconds is not None else settings.redis_cache_ttl_seconds
        try:
            self._client.set(key, json.dumps(payload), ex=ttl)
        except redis.RedisError as exc:
            logger.warning("Redis SET failed (%s); continuing without cache.", exc)

    def health_check(self) -> bool:
        try:
            return bool(self._client.ping())
        except redis.RedisError:
            return False


dispatch_cache = DispatchCache()
