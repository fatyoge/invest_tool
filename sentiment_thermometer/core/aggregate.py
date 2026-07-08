from __future__ import annotations
from datetime import datetime
from collections import defaultdict
from sentiment_thermometer.models import (
    ScoredItem, EventCluster, Temperature, ThemeReading, Confidence,
)
from sentiment_thermometer.core._view import to_view, AggView
from sentiment_thermometer.core.weights import weight
from sentiment_thermometer.core.calibrate import s_curve, detect_extreme, build_calibration_note


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _themes(views: list[AggView], ws, total_w, k) -> list[ThemeReading]:
    groups: dict = defaultdict(list)
    for v, w in zip(views, ws):
        groups[v.theme].append((v, w))
    out: list[ThemeReading] = []
    for theme, members in groups.items():
        tw = sum(w for _, w in members)
        sub_raw = (sum(v.sentiment * w for v, w in members) / tw) if tw > 0 else 0.0
        rep = max(members, key=lambda vw: vw[1])[0]
        out.append(ThemeReading(
            theme=theme, level=s_curve(sub_raw, k),
            sample_count=len(members),
            representative_summary=rep.summary or rep.title,
        ))
    out.sort(key=lambda tr: -tr.sample_count)
    return out


def _confidence(views: list[AggView], cfg) -> Confidence:
    n = len(views)
    by_type: dict = defaultdict(int)
    for v in views:
        by_type[v.source_type] += 1
    source_type_count = len(by_type)
    source_skew = (max(by_type.values()) / n) if n else 0.0
    window_completeness = 1.0 if n > 0 else 0.0
    if (n >= cfg.min_sample_n and source_type_count >= 2
            and source_skew < cfg.source_skew_penalty_threshold):
        completeness, discount = "high", None
    elif n >= cfg.min_sample_n // 2:
        completeness = "medium"
        discount = "样本量或信源多样性偏低，读数需打折"
    else:
        completeness = "low"
        discount = "样本量过少或信源单一，读数仅供参考"
    return Confidence(
        sample_n=n, source_type_count=source_type_count,
        source_skew=round(source_skew, 3), window_completeness=window_completeness,
        completeness=completeness, discount_note=discount,
    )


def aggregate(items: list[ScoredItem | EventCluster], *, entity, window,
              as_of: datetime, cfg) -> Temperature:
    views = [to_view(it) for it in items]
    n = len(views)
    if n == 0:
        return Temperature(
            entity=entity, window=window, level=50.0, dispersion=0.0, themes=[],
            extreme=None,
            confidence=Confidence(0, 0, 0.0, 0.0, "low", "无可用条目，无读数"),
            calibration=build_calibration_note(cfg), context=None,
            generated_at=as_of, meta={"sample_n": 0, "level_raw": 0.0, "empty": True},
        )

    ws = [weight(it, as_of, window, cfg) for it in items]
    total_w = sum(ws)
    if total_w > 0:
        level_raw = sum(v.sentiment * w for v, w in zip(views, ws)) / total_w
        var = sum(w * (v.sentiment - level_raw) ** 2 for v, w in zip(views, ws)) / total_w
    else:
        level_raw = 0.0
        var = 0.0
    dispersion = _clip01(var)
    level = s_curve(level_raw, cfg.s_curve_k)

    return Temperature(
        entity=entity, window=window, level=level, dispersion=dispersion,
        themes=_themes(views, ws, total_w, cfg.s_curve_k),
        extreme=detect_extreme(level, dispersion, cfg),
        confidence=_confidence(views, cfg),
        calibration=build_calibration_note(cfg), context=None,
        generated_at=as_of,
        meta={"sample_n": n, "level_raw": level_raw, "dispersion": dispersion},
    )
