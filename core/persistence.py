"""Checkpointer + optional Redis cache."""

from __future__ import annotations
from typing import Optional, Any
from config.settings import settings


def get_checkpointer():
    if settings.postgres_uri and not settings.use_memory_checkpointer:
        try:
            from langgraph.checkpoint.postgres import PostgresSaver
            # Caller should manage lifecycle in long-running servers;
            # from_conn_string returns a context-manager style saver in some versions.
            saver = PostgresSaver.from_conn_string(settings.postgres_uri)
            if hasattr(saver, "__enter__"):
                return saver.__enter__()
            return saver
        except Exception as e:
            print(f"[persistence] Postgres unavailable ({e}); using MemorySaver")
    from langgraph.checkpoint.memory import MemorySaver
    return MemorySaver()


def get_redis_client() -> Optional[Any]:
    if not settings.redis_url:
        return None
    try:
        import redis
        client = redis.from_url(settings.redis_url, decode_responses=True)
        client.ping()
        return client
    except Exception as e:
        print(f"[persistence] Redis unavailable ({e})")
        return None


class RedisCache:
    def __init__(self, ttl_seconds: int = 3600):
        self.client = get_redis_client()
        self.ttl = ttl_seconds

    def get(self, key: str) -> Optional[str]:
        if not self.client:
            return None
        try:
            return self.client.get(key)
        except Exception:
            return None

    def set(self, key: str, value: str) -> None:
        if not self.client:
            return
        try:
            self.client.setex(key, self.ttl, value)
        except Exception:
            pass
