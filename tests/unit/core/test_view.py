from datetime import datetime
from sentiment_thermometer.core._view import to_view, AggView
from sentiment_thermometer.models import (
    make_raw_item, make_scored_item, make_event_cluster, EventType, Theme,
)


def _scored(title="t", source_type="news", sentiment=0.4, materiality=0.5,
            theme=Theme.FINANCIALS, ts=None, summary="s"):
    ts = ts or datetime(2026, 7, 6)
    raw = make_raw_item(title=title, text=title, url="u", source_type=source_type,
                        source_name=source_type, timestamp=ts)
    return make_scored_item(raw=raw, sentiment=sentiment, materiality=materiality,
                            event_type=EventType.EARNINGS, theme=theme,
                            entities_mentioned=[], summary=summary, confidence=0.9)


def test_to_view_scored_item_flattens_raw_fields():
    s = _scored(title="标题", source_type="official", sentiment=0.7, materiality=0.8,
                theme=Theme.OPERATIONS, ts=datetime(2026, 7, 5, 9, 0), summary="摘要")
    v = to_view(s)
    assert isinstance(v, AggView)
    assert v.sentiment == 0.7 and v.materiality == 0.8
    assert v.theme == Theme.OPERATIONS and v.source_type == "official"
    assert v.timestamp == datetime(2026, 7, 5, 9, 0)
    assert v.summary == "摘要" and v.title == "标题"


def test_to_view_event_cluster_uses_cluster_fields_and_last_seen():
    m1 = _scored(title="平安银行业绩大增", source_type="news", sentiment=0.8,
                 materiality=0.7, ts=datetime(2026, 7, 5), summary="业绩大增")
    m2 = _scored(title="平安银行净利增长", source_type="official", sentiment=0.6,
                 materiality=0.9, ts=datetime(2026, 7, 6), summary="净利增长")
    c = make_event_cluster([m1, m2])
    v = to_view(c)
    assert v.sentiment == c.sentiment and v.materiality == c.materiality     # 0.9 max
    assert v.theme == c.theme and v.source_type == c.source_type
    assert v.timestamp == c.last_seen            # recency 用最新报道时间（事件仍新鲜）
    assert v.summary == c.summary and v.title == c.title
