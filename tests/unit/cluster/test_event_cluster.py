from datetime import datetime
from sentiment_thermometer.cluster.event_cluster import cluster_events
from sentiment_thermometer.models import (
    make_raw_item, make_scored_item, make_event_cluster, ScoredItem, EventCluster,
    EventType, Theme,
)
from sentiment_thermometer.config import default_config


def _s(title, etype=EventType.EARNINGS, source_type="news", sentiment=0.3,
        materiality=0.3, theme=Theme.FINANCIALS, ts=None, summary=None):
    ts = ts or datetime(2026, 7, 6)
    raw = make_raw_item(title=title, text=title, url="u", source_type=source_type,
                        source_name=source_type, timestamp=ts)
    return make_scored_item(raw=raw, sentiment=sentiment, materiality=materiality,
                            event_type=etype, theme=theme, entities_mentioned=[],
                            summary=summary if summary is not None else title, confidence=0.9)


def test_clusters_same_event_same_type():
    # 不同标题 + 共享长摘要 → 高 jaccard(~0.66) ≥ 阈值 → 聚为一簇
    summary = "平安银行发布的上半年财报显示，净利润同比实现较大幅度增长，营收与资产质量均稳步提升。"
    items = [
        _s("平安银行上半年净利润同比增长", summary=summary),
        _s("平安银行中报业绩超预期", summary=summary),
    ]
    out = cluster_events(items, default_config())
    assert len(out) == 1
    assert isinstance(out[0], EventCluster) and out[0].item_count == 2


def test_does_not_cluster_different_event_type():
    # 标题+摘要完全相同，但 event_type 不同 → 分桶不同 → 不聚类
    items = [
        _s("平安银行业绩大增", etype=EventType.EARNINGS, summary="同一文本"),
        _s("平安银行业绩大增", etype=EventType.REGULATORY, summary="同一文本"),
    ]
    out = cluster_events(items, default_config())
    assert len(out) == 2 and all(isinstance(x, ScoredItem) for x in out)


def test_does_not_cluster_unrelated_events():
    items = [
        _s("平安银行业绩大增", summary="平安银行上半年净利润同比增长"),
        _s("某光伏公司中标大单", summary="某光伏公司中标海外大额订单"),  # 完全不同
    ]
    out = cluster_events(items, default_config())
    assert len(out) == 2 and all(isinstance(x, ScoredItem) for x in out)


def test_min_size_singletons_passthrough():
    out = cluster_events([_s("孤立条目")], default_config())
    assert len(out) == 1 and isinstance(out[0], ScoredItem)


def test_respects_cluster_min_size():
    cfg = default_config()
    cfg.cluster_min_size = 3
    items = [_s("同一事件报道", summary="同一事件摘要"),
             _s("同一事件报道", summary="同一事件摘要")]  # 仅 2 条 < min_size=3
    out = cluster_events(items, cfg)
    assert len(out) == 2 and all(isinstance(x, ScoredItem) for x in out)


def test_empty_input():
    assert cluster_events([], default_config()) == []


def test_deterministic_and_order_independent():
    base = [_s("同一事件报道", summary="同一事件摘要"),
            _s("同一事件报道", summary="同一事件摘要"),
            _s("另一无关新闻", summary="完全不同的内容")]
    a = cluster_events(base, default_config())
    b = cluster_events(list(reversed(base)), default_config())
    # 聚类结果集合等价（1 cluster + 1 singleton），且输出按原始语义稳定
    assert len(a) == 2 and len(b) == 2
    a_cluster = [x for x in a if isinstance(x, EventCluster)]
    b_cluster = [x for x in b if isinstance(x, EventCluster)]
    assert len(a_cluster) == 1 and len(b_cluster) == 1
