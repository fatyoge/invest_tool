from __future__ import annotations
from sentiment_thermometer.adapters.cn._columns import parse_cn_ref, pick, parse_time
from sentiment_thermometer.models import RawItem, make_raw_item


NEWS_TITLE = ["新闻标题", "标题"]
NEWS_CONTENT = ["新闻内容", "内容", "正文"]
NEWS_TIME = ["发布时间", "时间", "日期"]
NEWS_SOURCE = ["文章来源", "来源"]
NEWS_URL = ["新闻链接", "链接", "url"]

SOCIAL_KEYWORDS = ("股吧", "雪球", "自媒体", "微博")


def _classify_source(name: str) -> str:
    return "social" if any(k in name for k in SOCIAL_KEYWORDS) else "news"


class EastmoneyNewsAdapter:
    market = "CN"
    source_type = "news"
    key = "cn.eastmoney_news"

    def __init__(self, fetcher=None):
        self._fetcher = fetcher

    def _default_fetcher(self, code):
        import akshare as ak
        return ak.stock_news_em(symbol=code)

    def _fetch_df(self, code):
        f = self._fetcher or self._default_fetcher
        return f(code)

    def fetch(self, entity, window, as_of) -> list[RawItem]:
        code, _ = parse_cn_ref(entity.ref)
        df = self._fetch_df(code)
        rows = df.to_dict("records") if df is not None else []
        start = window.start_date(as_of.date())
        end = window.end_date(as_of.date())
        out: list[RawItem] = []
        for row in rows:
            title = pick(row, NEWS_TITLE).strip()
            if not title:
                continue
            ts = parse_time(pick(row, NEWS_TIME))
            if ts is None:
                continue
            if not (start <= ts.date() <= end):
                continue
            name = pick(row, NEWS_SOURCE)
            out.append(make_raw_item(
                title=title,
                text=pick(row, NEWS_CONTENT) or title,
                url=pick(row, NEWS_URL),
                source_type=_classify_source(name),
                source_name=name or "东方财富",
                timestamp=ts,
                lang="zh",
                raw_meta={"source_key": self.key},
            ))
        return out
