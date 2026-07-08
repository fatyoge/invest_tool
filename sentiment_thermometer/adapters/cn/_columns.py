from __future__ import annotations
from datetime import datetime


def parse_cn_ref(ref: str) -> tuple[str, str]:
    ref = (ref or "").strip()
    for suffix, market in ((".SZ", "深证"), (".SH", "沪证"), (".BJ", "北证")):
        if ref.endswith(suffix):
            return ref[:-len(suffix)], market
    return ref, "深证"


def pick(row: dict, candidates: list[str], default: str = "") -> str:
    for c in candidates:
        if c in row:
            v = row[c]
            if v is not None and str(v) != "nan":
                return str(v)
    return default


def parse_time(s: str):
    s = (s or "").strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None
