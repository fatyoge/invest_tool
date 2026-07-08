from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional


def _clip(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


class EventType(str, Enum):
    EARNINGS = "earnings"
    REGULATORY = "regulatory"
    MANAGEMENT = "management"
    PRODUCT = "product"
    MA = "ma"
    MACRO = "macro"
    OTHER = "other"


class Theme(str, Enum):
    OPERATIONS = "operations"      # 经营
    FINANCIALS = "financials"      # 财务
    MARKET = "market"              # 市场
    COMPETITION = "competition"    # 竞争
    PRODUCT = "product"            # 产品
    TECHNOLOGY = "technology"      # 技术


@dataclass(frozen=True)
class RawItem:
    title: str
    text: str
    url: str
    source_type: str          # "news" | "social" | "official" | "industry"
    source_name: str
    timestamp: datetime
    lang: str
    raw_meta: dict[str, Any]


def make_raw_item(*, title, text, url, source_type, source_name, timestamp, lang="zh", raw_meta=None) -> RawItem:
    return RawItem(
        title=title or "", text=text or "", url=url or "", source_type=source_type,
        source_name=source_name or "", timestamp=timestamp, lang=lang,
        raw_meta=raw_meta if raw_meta is not None else {},
    )


@dataclass(frozen=True)
class ScoredItem:
    raw: RawItem
    sentiment: float          # [-1, 1]
    materiality: float        # [0, 1]
    event_type: EventType
    theme: Theme
    entities_mentioned: list[str]
    summary: str
    confidence: float         # [0, 1]


def make_scored_item(*, raw, sentiment, materiality, event_type, theme,
                     entities_mentioned, summary, confidence) -> ScoredItem:
    return ScoredItem(
        raw=raw,
        sentiment=_clip(float(sentiment), -1.0, 1.0),
        materiality=_clip(float(materiality), 0.0, 1.0),
        event_type=EventType(event_type),
        theme=Theme(theme),
        entities_mentioned=list(entities_mentioned),
        summary=summary or "",
        confidence=_clip(float(confidence), 0.0, 1.0),
    )


@dataclass(frozen=True)
class ExtremeFlag:
    direction: str            # "pessimism" | "optimism" | "divergence"
    strength: float           # [0, 1]
    triggered_by: str


@dataclass(frozen=True)
class Confidence:
    sample_n: int
    source_type_count: int
    source_skew: float
    window_completeness: float
    completeness: str         # "low" | "medium" | "high"
    discount_note: Optional[str]


@dataclass(frozen=True)
class CalibrationNote:
    method: str
    s_curve_k: float
    extreme_method: str
    p10: float
    p90: float
    known_limits: list[str]


@dataclass(frozen=True)
class ThemeReading:
    theme: Theme
    level: float              # [0, 100] 子温度
    sample_count: int
    representative_summary: str


@dataclass(frozen=True)
class Context:
    kline_note: Optional[str] = None
    fund_flow_note: Optional[str] = None
    valuation_note: Optional[str] = None


@dataclass(frozen=True)
class Temperature:
    entity: Any               # Entity（避免循环 import，类型放宽）
    window: Any               # TimeWindow
    level: float              # [0, 100]
    dispersion: float         # [0, 1]
    themes: list[ThemeReading]
    extreme: Optional[ExtremeFlag]
    confidence: Confidence
    calibration: CalibrationNote
    context: Optional[Context]
    generated_at: datetime
    meta: dict[str, Any] = field(default_factory=dict)
