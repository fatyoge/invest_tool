from __future__ import annotations
import time
from typing import Callable
from sentiment_thermometer.models import RawItem


class TTLCache:
    def __init__(self, ttl_seconds: float, clock: Callable[[], float] = time.time):
        self._ttl = ttl_seconds
        self._clock = clock
        self._store: dict[str, tuple[float, object]] = {}

    def get(self, key: str):
        rec = self._store.get(key)
        if rec is None:
            return None
        ts, val = rec
        if self._clock() - ts > self._ttl:
            self._store.pop(key, None)
            return None
        return val

    def set(self, key: str, value) -> None:
        self._store[key] = (self._clock(), value)


def with_retry(fn: Callable, *, attempts: int, backoff_seconds, sleep=time.sleep):
    last_exc = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 — 免费源任何异常都重试
            last_exc = e
            if i < attempts - 1:
                delay = backoff_seconds[i] if i < len(backoff_seconds) else backoff_seconds[-1]
                sleep(delay)
    assert last_exc is not None
    raise last_exc


def fetch_with_resilience(adapter, entity, window, as_of, *,
                          cache: TTLCache, cache_key: str,
                          backoff_seconds, sleep=time.sleep) -> list[RawItem]:
    try:
        items = with_retry(
            lambda: adapter.fetch(entity, window, as_of),
            attempts=len(backoff_seconds) if len(backoff_seconds) > 0 else 1,
            backoff_seconds=backoff_seconds, sleep=sleep,
        )
        cache.set(cache_key, items)
        return items
    except Exception:
        cached = cache.get(cache_key)
        return cached if cached is not None else []
