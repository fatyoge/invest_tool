import os
from datetime import datetime
import pytest
from sentiment_thermometer import read, Entity, TimeWindow, Temperature
from sentiment_thermometer.adapters.base import FakeAdapter
from sentiment_thermometer.adapters.retry import TTLCache
from sentiment_thermometer.scoring.llm_client import FakeLLMClient
from sentiment_thermometer.models import make_raw_item
from sentiment_thermometer.config import default_config


def _registry():
    news = make_raw_item(title="业绩平稳增长", text="业绩平稳增长", url="u",
                         source_type="news", source_name="东方财富",
                         timestamp=datetime(2026, 7, 6))
    official = make_raw_item(title="收到立案调查通知", text="公司收到立案调查通知",
                             url="", source_type="official", source_name="巨潮资讯",
                             timestamp=datetime(2026, 7, 6))
    return {
        "cn.eastmoney_news": FakeAdapter([news], key="cn.eastmoney_news", source_type="news"),
        "cn.cninfo": FakeAdapter([official], key="cn.cninfo", source_type="official"),
    }


def _payload():
    return {"items": [
        {"index": 0, "sentiment": 0.2, "materiality": 0.2, "event_type": "earnings",
         "theme": "financials", "confidence": 0.5, "summary": "平稳"},
        {"index": 1, "sentiment": -0.9, "materiality": 0.95, "event_type": "regulatory",
         "theme": "operations", "confidence": 0.95, "summary": "立案"},
    ]}


def test_read_end_to_end_offline():
    t = read(Entity("stock", "000001.SZ", "CN"), TimeWindow(days=7),
             cfg=default_config(), llm_client=FakeLLMClient(_payload()),
             as_of=datetime(2026, 7, 7, 12, 0), registry=_registry(),
             cache=TTLCache(ttl_seconds=60, clock=lambda: 0.0))
    assert isinstance(t, Temperature)
    assert t.confidence.sample_n == 2
    assert t.level < 50.0                                   # 高重要性利空主导
    assert t.extreme is not None and t.extreme.direction == "pessimism"
    assert len(t.themes) == 2


def test_read_dedups_before_scoring():
    dup_news = [make_raw_item(title="同一标题", text="同一标题", url="u", source_type="news",
                              source_name="n", timestamp=datetime(2026, 7, 6))] * 3
    reg = {"cn.eastmoney_news": FakeAdapter(dup_news, key="cn.eastmoney_news"),
           "cn.cninfo": FakeAdapter([], key="cn.cninfo")}
    t = read(Entity("stock", "000001.SZ", "CN"), TimeWindow(days=7),
             cfg=default_config(), llm_client=FakeLLMClient({"items": [
                 {"index": 0, "sentiment": 0.5, "materiality": 0.5, "event_type": "earnings",
                  "theme": "financials", "confidence": 0.8, "summary": "x"}]}),
             as_of=datetime(2026, 7, 7, 12, 0), registry=reg,
             cache=TTLCache(ttl_seconds=60, clock=lambda: 0.0))
    assert t.confidence.sample_n == 1   # 3 条转载去重为 1


@pytest.mark.skipif(not os.environ.get("SENTIMENT_LIVE"),
                    reason="live smoke; set SENTIMENT_LIVE=1 and ZHIPUAI_API_KEY to run")
def test_read_live_smoke():
    t = read(Entity("stock", "000001.SZ", "CN"), TimeWindow(days=7))
    assert isinstance(t, Temperature)
    assert 0.0 <= t.level <= 100.0
