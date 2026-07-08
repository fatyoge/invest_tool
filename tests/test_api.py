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


def test_read_clusters_same_event_anti_dilution():
    # 10 条 news「业绩平稳」：标题各异(过 dedup) + 摘要相同(进 cluster) + 1 条 official 重大利空
    summary_ok = "平安银行上半年业绩平稳增长净利润同比上升营收稳定"
    titles = ["新华财经报道", "证券时报观察", "财联社快讯", "中证报评论", "上证报讯",
              "21世纪报道", "第一财经观察", "经济通快讯", "界面新闻讯", "澎湃财经"]
    TS = datetime(2026, 7, 6)
    news = [make_raw_item(title=t, text=summary_ok, url=f"u{i}", source_type="news",
                          source_name="新华财经", timestamp=TS) for i, t in enumerate(titles)]
    official = make_raw_item(title="关于收到立案调查通知的公告", text="公司收到立案调查通知",
                             url="", source_type="official", source_name="巨潮资讯", timestamp=TS)
    reg = {"cn.eastmoney_news": FakeAdapter(news, key="cn.eastmoney_news"),
           "cn.cninfo": FakeAdapter([official], key="cn.cninfo")}
    payload = {"items": [
        *[{"index": i, "sentiment": 0.3, "materiality": 0.3, "event_type": "earnings",
           "theme": "financials", "confidence": 0.8, "summary": summary_ok} for i in range(10)],
        {"index": 10, "sentiment": -0.9, "materiality": 0.95, "event_type": "regulatory",
         "theme": "operations", "confidence": 0.95, "summary": "立案调查"},
    ]}

    cfg_on = default_config()                                   # cluster_enabled=True
    t_on = read(Entity("stock", "000001.SZ", "CN"), TimeWindow(days=7),
                cfg=cfg_on, llm_client=FakeLLMClient(payload),
                as_of=datetime(2026, 7, 7, 12, 0), registry=reg,
                cache=TTLCache(ttl_seconds=60, clock=lambda: 0.0))
    cfg_off = default_config(); cfg_off.cluster_enabled = False
    t_off = read(Entity("stock", "000001.SZ", "CN"), TimeWindow(days=7),
                 cfg=cfg_off, llm_client=FakeLLMClient(payload),
                 as_of=datetime(2026, 7, 7, 12, 0), registry=reg,
                 cache=TTLCache(ttl_seconds=60, clock=lambda: 0.0))

    assert t_on.confidence.sample_n == 2       # 10 条塌缩为 1 簇 + 1 单例
    assert t_off.confidence.sample_n == 11     # 不聚类：11 条原样进聚合
    assert t_on.level < t_off.level            # 抗稀释：聚类后重大利空更主导
    assert t_on.level < 50.0                   # 净利空


def test_event_cluster_is_public_export():
    from sentiment_thermometer import EventCluster
    assert EventCluster is not None
