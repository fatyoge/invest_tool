from __future__ import annotations
from sentiment_thermometer.models import RawItem


def shingles(text: str, k: int) -> frozenset[str]:
    if not text or len(text) < k:
        return frozenset([text]) if text else frozenset()
    return frozenset(text[i:i + k] for i in range(len(text) - k + 1))


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def dedup_items(items: list[RawItem], *, jaccard_threshold: float = 0.8, k: int = 4) -> list[RawItem]:
    kept: list[RawItem] = []
    kept_shingles: list[frozenset[str]] = []
    for it in items:
        title = (it.title or "").strip()
        if not title:
            kept.append(it)                 # 空标题视为唯一
            continue
        s = shingles(title, k)
        if any(jaccard(s, prev) >= jaccard_threshold for prev in kept_shingles):
            continue                        # 近邻转载，丢弃
        kept.append(it)
        kept_shingles.append(s)
    return kept
