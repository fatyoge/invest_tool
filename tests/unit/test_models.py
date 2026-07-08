from datetime import datetime
import pytest
from sentiment_thermometer.models import (
    RawItem, ScoredItem, Temperature, ExtremeFlag, Confidence, CalibrationNote,
    ThemeReading, Context, EventType, Theme, make_raw_item, make_scored_item,
    EventCluster, make_event_cluster,
)


def test_make_raw_item_clips_and_builds():
    r = make_raw_item(
        title="净利润同比下降", text="公司净利润同比下降20%", url="http://x/1",
        source_type="news", source_name="东方财富网", timestamp=datetime(2026, 7, 6),
        lang="zh", raw_meta={"k": "v"},
    )
    assert r.title == "净利润同比下降"
    assert isinstance(r, RawItem)
    assert r.raw_meta == {"k": "v"}


def test_make_scored_item_clips_ranges():
    s = make_scored_item(
        raw=__import__("sentiment_thermometer.models", fromlist=["RawItem"]).RawItem(
            title="t", text="t", url="u", source_type="news", source_name="n",
            timestamp=datetime(2026, 7, 6), lang="zh", raw_meta={},
        ),
        sentiment=5.0, materiality=2.0, event_type=EventType.REGULATORY,
        theme=Theme.FINANCIALS, entities_mentioned=["X"], summary="s", confidence=9.0,
    )
    assert s.sentiment == 1.0      # 裁剪到 [-1, 1]
    assert s.materiality == 1.0    # 裁剪到 [0, 1]
    assert s.confidence == 1.0     # 裁剪到 [0, 1]


def test_temperature_is_frozen():
    t = Temperature(
        entity=None, window=None, level=50.0, dispersion=0.1, themes=[],
        extreme=None, confidence=Confidence(sample_n=0, source_type_count=0,
            source_skew=0.0, window_completeness=1.0, completeness="low", discount_note=None),
        calibration=CalibrationNote(method="heuristic_sigmoid_v1", s_curve_k=2.0,
            extreme_method="static_percentile_20_80", p10=20.0, p90=80.0, known_limits=[]),
        context=None, generated_at=datetime(2026, 7, 7), meta={},
    )
    with pytest.raises(Exception):
        t.level = 99  # frozen dataclass 不可变


def _member(title, source_type, sentiment, materiality, theme, ts, summary=None, confidence=0.9):
    raw = make_raw_item(title=title, text=title, url="u", source_type=source_type,
                        source_name=source_type, timestamp=ts)
    return make_scored_item(raw=raw, sentiment=sentiment, materiality=materiality,
                            event_type=EventType.EARNINGS, theme=theme,
                            entities_mentioned=[], summary=summary or title, confidence=confidence)


def test_make_event_cluster_aggregates_members():
    ts1 = datetime(2026, 7, 5); ts2 = datetime(2026, 7, 6)
    m1 = _member("平安银行业绩大增", "news",      sentiment=0.8, materiality=0.7,
                 theme=Theme.FINANCIALS, ts=ts1, summary="业绩大增", confidence=0.9)
    m2 = _member("平安银行净利增长", "official",  sentiment=0.6, materiality=0.9,
                 theme=Theme.FINANCIALS, ts=ts2, summary="净利增长", confidence=0.95)
    c = make_event_cluster([m1, m2])
    assert isinstance(c, EventCluster)
    assert c.event_type == EventType.EARNINGS
    assert c.materiality == 0.9                       # max
    assert c.item_count == 2
    assert c.source_span == 2                         # news + official
    assert c.first_seen == ts1 and c.last_seen == ts2
    # materiality 加权均值：(0.8*0.7 + 0.6*0.9)/(0.7+0.9) = 1.10/1.6 = 0.6875
    assert abs(c.sentiment - 0.6875) < 1e-9
    assert c.theme == Theme.FINANCIALS                # modal
    assert c.source_type == "news"                    # 两类各 1 票 → 取最早出现(m1=news)
    # 代表 = 最高 (materiality, confidence) = m2
    assert c.summary == "净利增长" and c.title == "平安银行净利增长"
    assert c.members == (m1, m2)


def test_event_cluster_is_frozen():
    c = make_event_cluster([_member("t", "news", 0.1, 0.2, Theme.MARKET, datetime(2026, 7, 6))])
    with pytest.raises(Exception):
        c.materiality = 0.99   # frozen 不可变
