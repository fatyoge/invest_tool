from datetime import datetime
import pytest
from sentiment_thermometer.models import (
    RawItem, ScoredItem, Temperature, ExtremeFlag, Confidence, CalibrationNote,
    ThemeReading, Context, EventType, Theme, make_raw_item, make_scored_item,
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
