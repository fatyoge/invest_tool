import pytest
from sentiment_thermometer.core.calibrate import s_curve, detect_extreme, build_calibration_note
from sentiment_thermometer.models import ExtremeFlag


def test_s_curve_endpoints_and_center(cfg):
    assert abs(s_curve(0.0, cfg.s_curve_k) - 50.0) < 1e-9
    lo = s_curve(-1.0, cfg.s_curve_k)
    hi = s_curve(1.0, cfg.s_curve_k)
    assert 10.0 < lo < 15.0          # ≈11.9
    assert 85.0 < hi < 90.0          # ≈88.1
    assert s_curve(0.5, cfg.s_curve_k) > 70.0   # 中段接近线性(≈73.1)


def test_detect_extreme_pessimism(cfg):
    f = detect_extreme(10.0, 0.1, cfg)
    assert isinstance(f, ExtremeFlag) and f.direction == "pessimism"
    assert 0.0 <= f.strength <= 1.0


def test_detect_extreme_optimism(cfg):
    f = detect_extreme(90.0, 0.1, cfg)
    assert f.direction == "optimism"


def test_detect_extreme_divergence(cfg):
    f = detect_extreme(50.0, 0.6, cfg)
    assert f.direction == "divergence"


def test_detect_extreme_none(cfg):
    assert detect_extreme(50.0, 0.1, cfg) is None


def test_calibration_note_fields(cfg):
    n = build_calibration_note(cfg)
    assert n.method == "heuristic_sigmoid_v1"
    assert n.s_curve_k == cfg.s_curve_k
    assert n.p10 == cfg.extreme_p10 and n.p90 == cfg.extreme_p90
    assert len(n.known_limits) >= 1
