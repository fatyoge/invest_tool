from __future__ import annotations
import math
from sentiment_thermometer.models import ExtremeFlag, CalibrationNote


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def s_curve(level_raw: float, k: float) -> float:
    x = max(-1.0, min(1.0, float(level_raw)))
    return 100.0 / (1.0 + math.exp(-k * x))


def detect_extreme(level: float, dispersion: float, cfg):
    if level < cfg.extreme_p10:
        strength = (cfg.extreme_p10 - level) / cfg.extreme_p10
        return ExtremeFlag("pessimism", _clip01(strength), "level<p10")
    if level > cfg.extreme_p90:
        strength = (level - cfg.extreme_p90) / (100.0 - cfg.extreme_p90)
        return ExtremeFlag("optimism", _clip01(strength), "level>p90")
    if dispersion > cfg.dispersion_risk_threshold:
        span = 1.0 - cfg.dispersion_risk_threshold
        strength = (dispersion - cfg.dispersion_risk_threshold) / span if span > 0 else 1.0
        return ExtremeFlag("divergence", _clip01(strength), "dispersion>thr")
    return None


def build_calibration_note(cfg) -> CalibrationNote:
    return CalibrationNote(
        method="heuristic_sigmoid_v1",
        s_curve_k=cfg.s_curve_k,
        extreme_method="static_percentile_20_80",
        p10=cfg.extreme_p10,
        p90=cfg.extreme_p90,
        known_limits=["v1 启发式校准，尚无人工标注样本与历史分布；极端阈值为静态 20/80"],
    )
