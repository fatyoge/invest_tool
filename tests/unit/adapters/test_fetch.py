from datetime import datetime
from sentiment_thermometer.adapters.fetch import default_registry, cache_key, fetch_all
from sentiment_thermometer.adapters.base import FakeAdapter
from sentiment_thermometer.adapters.retry import TTLCache
from sentiment_thermometer.entity import Entity, TimeWindow, SourceQuery
from sentiment_thermometer.models import make_raw_item
from sentiment_thermometer.config import default_config


def test_default_registry_has_cn_sources():
    reg = default_registry()
    assert "cn.eastmoney_news" in reg and "cn.cninfo" in reg


def test_fetch_all_routes_and_concatenates():
    a = make_raw_item(title="a", text="a", url="u", source_type="news",
                      source_name="n", timestamp=datetime(2026, 7, 6))
    b = make_raw_item(title="b", text="b", url="u", source_type="official",
                      source_name="巨潮", timestamp=datetime(2026, 7, 6))
    registry = {
        "cn.eastmoney_news": FakeAdapter([a], key="cn.eastmoney_news"),
        "cn.cninfo": FakeAdapter([b], key="cn.cninfo"),
        "cn.unknown": FakeAdapter([], key="cn.unknown"),
    }
    queries = [SourceQuery("cn.eastmoney_news", "news", "000001.SZ"),
               SourceQuery("cn.cninfo", "official", "000001.SZ"),
               SourceQuery("cn.not_registered", "news", "000001.SZ")]
    cache = TTLCache(ttl_seconds=60, clock=lambda: 0.0)
    out = fetch_all(Entity("stock", "000001.SZ", "CN"), queries, TimeWindow(days=7),
                    datetime(2026, 7, 7), registry=registry, cache=cache,
                    cfg=default_config(), sleep=lambda s: None)
    assert [x.title for x in out] == ["a", "b"]  # 未注册 key 被跳过


def test_cache_key_is_deterministic():
    k1 = cache_key("cn.eastmoney_news", "000001.SZ", TimeWindow(days=7),
                   datetime(2026, 7, 7, 12, 0))
    k2 = cache_key("cn.eastmoney_news", "000001.SZ", TimeWindow(days=7),
                   datetime(2026, 7, 7, 9, 0))
    assert k1 == k2  # 同 entity/window/天 -> 同 key（as_of 时分秒不影响）
