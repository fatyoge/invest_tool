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


@dataclass(frozen=True)
class EventCluster:
    event_type: EventType
    sentiment: float                 # [-1, 1]
    materiality: float               # [0, 1]
    theme: Theme
    item_count: int
    source_span: int
    first_seen: datetime
    last_seen: datetime
    summary: str
    source_type: str
    title: str
    members: tuple[ScoredItem, ...]


def _mode(values):
    """众数；同票取最早出现。values 元素须可哈希（Theme Enum / str）。"""
    freq: dict = {}
    first: dict = {}
    for i, v in enumerate(values):
        freq[v] = freq.get(v, 0) + 1
        first.setdefault(v, i)
    return max(freq, key=lambda v: (freq[v], -first[v]))


def make_event_cluster(members: list[ScoredItem]) -> EventCluster:
    members = list(members)
    if not members:
        raise ValueError("make_event_cluster requires at least one member")
    wsum = sum(m.materiality for m in members)
    if wsum > 0:
        sentiment = sum(m.sentiment * m.materiality for m in members) / wsum
    else:
        sentiment = sum(m.sentiment for m in members) / len(members)
    rep = max(members, key=lambda m: (m.materiality, m.confidence))
    return EventCluster(
        event_type=members[0].event_type,
        sentiment=_clip(sentiment, -1.0, 1.0),
        materiality=max(m.materiality for m in members),
        theme=_mode([m.theme for m in members]),
        item_count=len(members),
        source_span=len({m.raw.source_type for m in members}),
        first_seen=min(m.raw.timestamp for m in members),
        last_seen=max(m.raw.timestamp for m in members),
        summary=rep.summary or rep.raw.title,
        source_type=_mode([m.raw.source_type for m in members]),
        title=rep.raw.title,
        members=tuple(members),
    )
