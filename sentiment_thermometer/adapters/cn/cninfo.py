from __future__ import annotations
from sentiment_thermometer.adapters.cn._columns import parse_cn_ref, pick, parse_time
from sentiment_thermometer.models import RawItem, make_raw_item


CNINFO_TITLE = ["公告标题", "标题"]
CNINFO_TIME = ["公告时间", "公告日期", "时间", "日期"]


class CninfoAdapter:
    market = "CN"
    source_type = "official"
    key = "cn.cninfo"

    def __init__(self, fetcher=None):
        self._fetcher = fetcher

    def _default_fetcher(self, code, market, start, end):
        import akshare as ak
        return ak.stock_zh_a_disclosure_report_cninfo(
            symbol=code, market=market, start_date=start, end_date=end)

    def _fetch_df(self, code, market, start, end):
        f = self._fetcher or self._default_fetcher
        return f(code, market, start, end)

    def fetch(self, entity, window, as_of) -> list[RawItem]:
        code, market = parse_cn_ref(entity.ref)
        start = window.start_date(as_of.date()).strftime("%Y%m%d")
        end = window.end_date(as_of.date()).strftime("%Y%m%d")
        df = self._fetch_df(code, market, start, end)
        rows = df.to_dict("records") if df is not None else []
        start_d = window.start_date(as_of.date())
        end_d = window.end_date(as_of.date())
        out: list[RawItem] = []
        for row in rows:
            title = pick(row, CNINFO_TITLE).strip()
            if not title:
                continue
            ts = parse_time(pick(row, CNINFO_TIME)) or as_of
            if not (start_d <= ts.date() <= end_d):
                continue
            out.append(make_raw_item(
                title=title, text=title, url="", source_type="official",
                source_name="巨潮资讯", timestamp=ts, lang="zh",
                raw_meta={"source_key": self.key},
            ))
        return out
