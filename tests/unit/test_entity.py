from datetime import datetime, date
import pytest
from sentiment_thermometer.entity import Entity, TimeWindow, SourceQuery, resolve, STOCK_CN_SOURCES


def test_resolve_stock_yields_cn_source_queries():
    e = Entity(kind="stock", ref="000001.SZ", market="CN")
    qs = resolve(e, TimeWindow(days=7), as_of=datetime(2026, 7, 7, 12, 0), cfg=None)
    assert len(qs) == len(STOCK_CN_SOURCES)
    keys = {q.source_key for q in qs}
    assert keys == {k for k, _ in STOCK_CN_SOURCES}
    assert all(q.entity_ref == "000001.SZ" for q in qs)


def test_resolve_sector_not_implemented():
    e = Entity(kind="sector", ref="BK0001", market="CN")
    with pytest.raises(NotImplementedError):
        resolve(e, TimeWindow(days=7), as_of=datetime(2026, 7, 7), cfg=None)


def test_time_window_dates_and_age_fraction():
    as_of = datetime(2026, 7, 7, 12, 0)
    w = TimeWindow(days=7)
    assert w.end_date(as_of.date()) == date(2026, 7, 7)
    assert w.start_date(as_of.date()) == date(2026, 6, 30)
    # 4 天前的 item => age_fraction 4/7
    item_ts = datetime(2026, 7, 3, 12, 0)
    assert abs(w.age_fraction(item_ts, as_of) - 4.0/7.0) < 1e-6
