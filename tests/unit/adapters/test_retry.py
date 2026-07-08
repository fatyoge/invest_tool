import pytest
from datetime import datetime
from sentiment_thermometer.adapters.retry import TTLCache, with_retry, fetch_with_resilience
from sentiment_thermometer.adapters.base import FakeAdapter
from sentiment_thermometer.entity import Entity, TimeWindow
from sentiment_thermometer.models import make_raw_item


def test_with_retry_succeeds_after_retry():
    n = {"v": 0}; slept = []
    def fn():
        n["v"] += 1
        if n["v"] == 1:
            raise RuntimeError("boom")
        return "ok"
    out = with_retry(fn, attempts=3, backoff_seconds=(1, 2, 4), sleep=slept.append)
    assert out == "ok" and n["v"] == 2 and slept == [1]


def test_with_retry_raises_after_all_attempts():
    n = {"v": 0}; slept = []
    def fn():
        n["v"] += 1
        raise RuntimeError("x")
    with pytest.raises(RuntimeError):
        with_retry(fn, attempts=3, backoff_seconds=(0, 0, 0), sleep=slept.append)
    assert n["v"] == 3 and slept == [0, 0]


def test_ttl_cache_expiry():
    t = [0.0]
    cache = TTLCache(ttl_seconds=60, clock=lambda: t[0])
    cache.set("k", "v")
    assert cache.get("k") == "v"
    t[0] = 61.0
    assert cache.get("k") is None


def test_fetch_with_resilience_falls_back_to_cache():
    cache = TTLCache(ttl_seconds=60, clock=lambda: 0.0)
    cached = [make_raw_item(title="c", text="c", url="u", source_type="news",
                            source_name="n", timestamp=datetime(2026, 7, 6))]
    cache.set("k", cached)

    class BadAdapter:
        key = "bad"; market = "CN"; source_type = "news"
        def fetch(self, entity, window, as_of):
            raise RuntimeError("net down")

    out = fetch_with_resilience(BadAdapter(), Entity("stock", "000001.SZ", "CN"),
                                TimeWindow(days=7), datetime(2026, 7, 7),
                                cache=cache, cache_key="k",
                                backoff_seconds=(0, 0, 0), sleep=lambda s: None)
    assert out == cached


def test_fetch_with_resilience_caches_success():
    cache = TTLCache(ttl_seconds=60, clock=lambda: 0.0)
    items = [make_raw_item(title="a", text="a", url="u", source_type="news",
                           source_name="n", timestamp=datetime(2026, 7, 6))]
    fetch_with_resilience(FakeAdapter(items), Entity("stock", "000001.SZ", "CN"),
                          TimeWindow(days=7), datetime(2026, 7, 7),
                          cache=cache, cache_key="k",
                          backoff_seconds=(0, 0, 0), sleep=lambda s: None)
    assert cache.get("k") == items
