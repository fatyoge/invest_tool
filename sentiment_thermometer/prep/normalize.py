from __future__ import annotations
import re
from sentiment_thermometer.models import RawItem, make_raw_item


_FULLWIDTH_DIGITS = "０１２３４５６７８９"
_FULLWIDTH_PUNCT = {
    "，": ",", "。": ".", "：": ":", "；": ";", "！": "!", "？": "?",
    "（": "(", "）": ")", "＂": '"', "＇": "'", "％": "%", "～": "~",
    "「": '"', "」": '"', "【": "[", "】": "]", "　": " ",
}


def _build_table():
    t = {}
    for i, ch in enumerate(_FULLWIDTH_DIGITS):
        t[ord(ch)] = ord(str(i))
    t.update({ord(k): ord(v) for k, v in _FULLWIDTH_PUNCT.items()})
    return t


_TABLE = str.maketrans(_build_table())


def normalize_text(text) -> str:
    if not text:
        return ""
    # Translate fullwidth characters
    text = str(text).translate(_TABLE)
    # Remove spaces before punctuation
    text = re.sub(r'\s+([,.])', r'\1', text)
    # Collapse whitespace
    return " ".join(text.split())


def normalize_items(items: list[RawItem]) -> list[RawItem]:
    out = []
    for it in items:
        out.append(make_raw_item(
            title=normalize_text(it.title), text=normalize_text(it.text),
            url=it.url, source_type=it.source_type, source_name=it.source_name,
            timestamp=it.timestamp, lang=it.lang, raw_meta=dict(it.raw_meta),
        ))
    return out
