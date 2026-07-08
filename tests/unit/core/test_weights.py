from datetime import datetime
import math
from sentiment_thermometer.core.weights import source_credibility, recency_decay, novelty, weight
from sentiment_thermometer.entity import TimeWindow
from sentiment_thermometer.models import make_raw_item, make_scored_item, make_event_cluster, EventType, Theme
from sentiment_thermometer.config import default_config


def _scored(sent, mat, source_type, ts):
    raw = make_raw_item(title="t", text="t", url="u", source_type=source_type,
                        source_name="n", timestamp=ts)
    return make_scored_item(raw=raw, sentiment=sent, materiality=mat,
                            event_type=EventType.EARNINGS, theme=Theme.FINANCIALS,
                            entities_mentioned=[], summary="s", confidence=0.9)


def test_source_credibility_mapping_and_default(cfg):
    assert source_credibility("official", cfg) == 1.0
    assert source_credibility("news", cfg) == 0.8
    assert source_credibility("industry", cfg) == 0.6
    assert source_credibility("social", cfg) == 0.4
    assert source_credibility("unknown", cfg) == 0.4


def test_recency_decay_now_is_one_and_decays(cfg):
    as_of = datetime(2026, 7, 7, 12, 0)
    w = TimeWindow(days=7)
    now = datetime(2026, 7, 7, 12, 0)
    assert recency_decay(now, as_of, w, cfg) == 1.0
    half = datetime(2026, 7, 3, 12, 0)   # age_fraction=4/7
    assert abs(recency_decay(half, as_of, w, cfg) - math.exp(-1.5 * 4/7)) < 1e-9


def test_weight_combines_factors(cfg):
    as_of = datetime(2026, 7, 7, 12, 0)
    w = TimeWindow(days=7)
    s = _scored(sent=0.5, mat=0.8, source_type="news", ts=as_of)
    # materiality 0.8 * news 0.8 * recency 1.0 * novelty 1.0
    assert abs(weight(s, as_of, w, cfg) - 0.64) < 1e-9


def test_novelty_is_one(cfg):
    assert novelty(None, cfg) == 1.0


def test_weight_accepts_event_cluster(cfg):
    from sentiment_thermometer.core.weights import weight
    as_of = datetime(2026, 7, 7, 12, 0)
    w = TimeWindow(days=7)
    # 两个 official 成员，时间=as_of（recency=1.0）；materiality max=0.9；modal source=official(cred 1.0)
    m1 = _scored(sent=0.5, mat=0.9, source_type="official", ts=as_of)
    m2 = _scored(sent=0.4, mat=0.5, source_type="official", ts=as_of)
    c = make_event_cluster([m1, m2])
    # weight = materiality(0.9) * source_cred(official=1.0) * recency(1.0) * novelty(1.0) = 0.9
    assert abs(weight(c, as_of, w, cfg) - 0.9) < 1e-9
