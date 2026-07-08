from datetime import datetime
from sentiment_thermometer.core.aggregate import aggregate
from sentiment_thermometer.entity import Entity, TimeWindow
from sentiment_thermometer.models import (
    make_raw_item, make_scored_item, make_event_cluster, EventCluster,
    Theme, EventType, Temperature, ExtremeFlag,
)
from sentiment_thermometer.config import default_config


def _s(sent, mat, source_type, theme=Theme.FINANCIALS, etype=EventType.EARNINGS, ts=None):
    ts = ts or datetime(2026, 7, 6)
    raw = make_raw_item(title="t", text="t", url="u", source_type=source_type,
                        source_name=source_type, timestamp=ts)
    return make_scored_item(raw=raw, sentiment=sent, materiality=mat, event_type=etype,
                            theme=theme, entities_mentioned=[], summary="s", confidence=0.9)


def _agg(items, as_of=None):
    return aggregate(items, entity=Entity("stock", "000001.SZ", "CN"),
                     window=TimeWindow(days=7), as_of=as_of or datetime(2026, 7, 7, 12, 0),
                     cfg=default_config())


def test_aggregate_empty_is_neutral_low_confidence():
    t = _agg([])
    assert isinstance(t, Temperature)
    assert t.level == 50.0 and t.dispersion == 0.0
    assert t.themes == [] and t.extreme is None
    assert t.confidence.completeness == "low"
    assert t.meta.get("empty") is True


def test_aggregate_single_item():
    t = _agg([_s(0.8, 0.5, "news")])
    assert 70.0 < t.level < 95.0
    assert t.dispersion == 0.0
    assert len(t.themes) == 1 and t.themes[0].sample_count == 1


def test_aggregate_weighted_bullish_dominates():
    items = [_s(0.8, 0.9, "official"), _s(-0.8, 0.1, "social")]
    t = _agg(items)
    assert t.level > 75.0  # 高权重利好主导


def test_aggregate_materiality_dominates_bearish():
    items = [_s(0.2, 0.1, "social") for _ in range(4)] + [
        _s(-0.9, 0.95, "official", theme=Theme.OPERATIONS, etype=EventType.REGULATORY)]
    t = _agg(items)
    assert t.level < 20.0                                   # 1 条重大利空主导
    assert t.extreme is not None and t.extreme.direction == "pessimism"


def test_aggregate_dispersion_zero_unanimous_positive_when_split():
    unanimous = [_s(0.5, 0.5, "news") for _ in range(3)]
    assert _agg(unanimous).dispersion == 0.0
    split = [_s(1.0, 0.5, "news"), _s(-1.0, 0.5, "news")]
    assert _agg(split).dispersion > 0.0


def test_aggregate_themes_grouped_and_sorted():
    items = [_s(0.5, 0.5, "news", theme=Theme.FINANCIALS),
             _s(0.4, 0.5, "news", theme=Theme.FINANCIALS),
             _s(0.3, 0.5, "news", theme=Theme.MARKET)]
    t = _agg(items)
    assert len(t.themes) == 2
    assert t.themes[0].sample_count == 2 and t.themes[0].theme == Theme.FINANCIALS


def test_aggregate_confidence_high_and_low():
    high = _agg([_s(0.3, 0.5, "news") for _ in range(3)] +
                [_s(0.3, 0.5, "official") for _ in range(3)])
    assert high.confidence.completeness == "high"
    assert high.confidence.discount_note is None
    low = _agg([_s(0.3, 0.5, "news")])
    assert low.confidence.completeness == "low"
    assert low.confidence.discount_note is not None


def test_aggregate_accepts_event_cluster():
    # 1 个聚类（10 条「业绩平稳」塌缩：mat0.3 / sentiment+0.3 / modal news）+ 1 条重大利空单例
    flat_members = [_s(0.3, 0.3, "news", theme=Theme.FINANCIALS, etype=EventType.EARNINGS)
                    for _ in range(10)]
    cluster = make_event_cluster(flat_members)
    major = _s(-0.9, 0.95, "official", theme=Theme.OPERATIONS, etype=EventType.REGULATORY)
    t = _agg([cluster, major])
    assert isinstance(t, Temperature)
    assert t.confidence.sample_n == 2          # 1 cluster + 1 singleton
    assert t.level < 25.0                       # 重大利空主导（抗稀释）


def test_aggregate_cluster_dominates_more_than_diluted_singletons():
    # 同样 10 条 +0.3 不聚类（直接喂），会被稀释到接近中性
    diluted = [_s(0.3, 0.3, "news", theme=Theme.FINANCIALS, etype=EventType.EARNINGS)
               for _ in range(10)]
    diluted.append(_s(-0.9, 0.95, "official", theme=Theme.OPERATIONS, etype=EventType.REGULATORY))
    flat_members = [_s(0.3, 0.3, "news", theme=Theme.FINANCIALS, etype=EventType.EARNINGS)
                    for _ in range(10)]
    clustered = _agg([make_event_cluster(flat_members),
                      _s(-0.9, 0.95, "official", theme=Theme.OPERATIONS, etype=EventType.REGULATORY)])
    assert clustered.level < _agg(diluted).level   # 聚类后利空更主导
