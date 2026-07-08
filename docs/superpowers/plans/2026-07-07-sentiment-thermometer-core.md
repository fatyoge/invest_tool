# 情绪温度计核心（Phase 0–3）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建一个实体无关、市场无关的「情绪温度计」核心引擎，输入 `Entity(kind="stock", market="CN")` + 时间窗，输出一个校准过的结构化 `Temperature` 读数（级别 + 分歧度 + 主题 + 极端 + 置信 + 校准说明）。

**Architecture:** 自下而上四层，从「预处理」往上整条链路**实体/市场无关**，只认通用 `RawItem` / `ScoredItem`；只有最底层适配器知道 A 股/akshare。核心聚合 `core/aggregate.py` 是**纯函数**（不碰网络/LLM/时钟），全靠注入的 `as_of` 时间点。LLM 打分层用 provider 无关的 `LLMClient` 协议 + 智谱 GLM 具体实现，离线测试用 `FakeLLMClient`。akshare 适配器全部注入 `fetcher` 可调用对象以支持离线单测，并对易变列名做**多候选名映射**。

**Tech Stack:** Python 3.11（已装 3.11.9）· akshare 1.17.87（已装）· pandas（随 akshare）· pydantic v2（结构化 LLM 输出校验）· zhipuai SDK（智谱 GLM）· pytest 9.0.3（已装）。

## Global Constraints

- **范围**：仅 Phase 0–3（脚手架 → CN 适配器+容错+去重 → LLM 打分 → 纯函数聚合+校准+`read()`）。事件聚类 / Context(K线/资金流/PE) / CLI·HTML 报告 / 评估套件 / US·KR 适配器 / 本地模型适配 均为**后续 plan**，本 plan 不实现（其调用点用明确 `NotImplementedError` 占位，不留 TODO）。
- **实体读数**：`read()` 仅对 `Entity(kind="stock", market="CN")` 完整可用；`sector` / `market` 解析在本 plan 范围内**显式 raise NotImplementedError**（phase 7）。
- **LLM 提供商（已定）**：默认智谱 GLM（`zhipuai` SDK，`response_format={"type":"json_object"}` 结构化输出，默认模型 `glm-4.6`，`temperature=0.1`）。走 `LLMClient` 协议可配可换。
- **极端阈值（已定）**：v1 启发式静态基线 `p10=20 / p90=80`（spec §3.2/§12.2），写入 `Config` 可配；真校准留后续 labeled_sample 阶段。
- **校准曲线**：`level = 100·sigmoid(k·level_raw)`，默认 `k=2.0`（raw=0→50，raw=±1→≈88/12）。
- **无全局时钟**：所有时间敏感逻辑（时效衰减、窗口）接受注入的 `as_of: datetime`；模块内**禁止** `datetime.now()` / `date.today()`，唯一例外是 `api.read()` 顶层在 `as_of=None` 时取一次当前时间。
- **离线可测**：任何触碰网络/LLM 的对象，外部依赖（akshare 函数、SDK 调用）必须可注入；单测不联网、不要求真实 API key。
- **数据源现实（已核对 akshare 1.17.87）**：akshare **无** guba/雪球专用接口；新闻+社交文本同源来自 `stock_news_em`（其 `文章来源` 区分媒体/股吧/雪球）。本 plan 因此**合并** spec 中的 `social.py` 进 `eastmoney_news.py`（按行 `文章来源` 分类 `source_type`），仍产出 news/social/official **三类** source_type（满足 DoD §14「三源」）。`stock_hot_rank_detail_em`（股吧人气榜，数值非文本）延后到 phase 5 Context 层。
- **无 git 基线**：项目根 `D:/claude/invest_tool` 当前**非 git 仓库**，Task 1 的第一步执行 `git init` 使后续每 Task 末尾的提交步骤合法。

## File Structure（本 plan 范围内创建/修改的文件）

```
D:/claude/invest_tool/
├── pyproject.toml                  # T1 项目元数据 + 依赖(pydantic,zhipuai) + pytest 配置
├── .gitignore                      # T1
├── sentiment_thermometer/
│   ├── __init__.py                 # T1 空；T18 填充公开 API read/Entity/...
│   ├── config.py                   # T1 Config dataclass（所有阈值/权重/LLM 配置）
│   ├── models.py                   # T2 RawItem/ScoredItem/Temperature + 子类型 + 枚举
│   ├── entity.py                   # T3 Entity/TimeWindow/SourceQuery/resolve/parse_cn_ref
│   ├── adapters/
│   │   ├── __init__.py             # T4 空
│   │   ├── base.py                 # T4 SourceAdapter 协议 + FakeAdapter（测试用）
│   │   ├── retry.py                # T5 TTLCache + with_retry(可注入 backoff/sleep + 缓存兜底)
│   │   ├── fetch.py                # T10 source_key→adapter 注册表 + fetch_all 编排
│   │   └── cn/
│   │       ├── __init__.py         # T8 空
│   │       ├── _columns.py         # T8 多候选列名选取 helper + parse_cn_ref（共享）
│   │       ├── eastmoney_news.py   # T8 stock_news_em → RawItem（按行分类 news/social）
│   │       └── cninfo.py           # T9 stock_zh_a_disclosure_report_cninfo → RawItem(official)
│   ├── prep/
│   │   ├── __init__.py             # T6 空
│   │   ├── normalize.py            # T6 文本归一化（全角→半角 + 折叠空白）
│   │   └── dedup.py                # T7 标题近邻去重（shingling + Jaccard）
│   ├── scoring/
│   │   ├── __init__.py             # T11 空
│   │   ├── schema.py               # T11 Pydantic ItemScore/BatchScore 结构化契约
│   │   ├── prompt.py               # T12 build_messages（角色+防偏约束+JSON 指令）
│   │   ├── llm_client.py           # T13 LLMClient 协议 + ZhipuLLMClient + FakeLLMClient
│   │   └── llm_scorer.py           # T14 score() 批处理→list[ScoredItem]
│   ├── core/
│   │   ├── __init__.py             # T15 空
│   │   ├── weights.py              # T15 source_credibility/recency_decay/novelty/weight
│   │   ├── calibrate.py            # T16 s_curve + detect_extreme + build_calibration_note
│   │   └── aggregate.py            # T17 ★纯函数★ aggregate()→Temperature
│   └── api.py                      # T18 read() 编排
└── tests/
    ├── __init__.py                 # T1 空
    ├── conftest.py                 # T1 固定 as_of / Config fixture
    ├── unit/
    │   ├── test_config.py          # T1
    │   ├── test_models.py          # T2
    │   ├── test_entity.py          # T3
    │   ├── adapters/
    │   │   ├── __init__.py
    │   │   ├── test_base.py        # T4
    │   │   ├── test_retry.py       # T5
    │   │   ├── test_fetch.py       # T10
    │   │   └── cn/
    │   │       ├── __init__.py
    │   │       ├── test_columns.py # T8
    │   │       ├── test_eastmoney_news.py  # T8
    │   │       └── test_cninfo.py  # T9
    │   ├── prep/
    │   │   ├── __init__.py
    │   │   ├── test_normalize.py   # T6
    │   │   └── test_dedup.py       # T7
    │   ├── scoring/
    │   │   ├── __init__.py
    │   │   ├── test_schema.py      # T11
    │   │   ├── test_prompt.py      # T12
    │   │   ├── test_llm_client.py  # T13
    │   │   └── test_llm_scorer.py  # T14
    │   └── core/
    │       ├── __init__.py
    │       ├── test_weights.py     # T15
    │       ├── test_calibrate.py   # T16
    │       └── test_aggregate.py   # T17
    └── test_api.py                 # T18 端到端（FakeAdapter+FakeLLMClient，零网络）
```

**Deviation from spec §4.1（已说明）**：spec 列了独立 `adapters/cn/social.py`；akshare 现实中无独立社交接口，社交文本是 `stock_news_em` 的子集，故并入 `eastmoney_news.py` 按行分类。新增 `adapters/cn/_columns.py` 承载多候选列名映射与 `parse_cn_ref`（被两个 CN 适配器共享，DRY）。

---

## Phase 0 — 脚手架与类型契约

### Task 1: 项目脚手架 + 配置 `config.py`

**Files:**
- Create: `pyproject.toml`, `.gitignore`
- Create: `sentiment_thermometer/__init__.py`（空）, `sentiment_thermometer/config.py`
- Create: `tests/__init__.py`（空）, `tests/conftest.py`, `tests/unit/__init__.py`（空）, `tests/unit/test_config.py`

**Interfaces:**
- Produces: `Config`（见下），`default_config() -> Config`，pytest 固定 fixture `as_of`、`cfg`。

- [ ] **Step 1: 初始化 git 仓库与基础文件**

Run:
```bash
cd /d/claude/invest_tool
git init
```
Create `.gitignore`:
```
__pycache__/
*.py[cod]
.pytest_cache/
.venv/
venv/
.env
*.egg-info/
reports/
```

Create empty package markers `sentiment_thermometer/__init__.py`, `tests/__init__.py`, `tests/unit/__init__.py`（每个文件内容仅一行注释 `# package marker`）。

- [ ] **Step 2: 写 `pyproject.toml`**

Create `pyproject.toml`:
```toml
[project]
name = "sentiment-thermometer"
version = "0.1.0"
description = "Entity-agnostic sentiment thermometer core (Phase 0-3)"
requires-python = ">=3.11"
dependencies = [
    "akshare>=1.14",
    "pandas>=2.0",
    "pydantic>=2.0",
    "zhipuai>=2.1",
]

[project.optional-dependencies]
dev = ["pytest>=8"]

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q"
pythonpath = ["."]
```

- [ ] **Step 3: 写失败测试 `tests/unit/test_config.py`**

```python
from sentiment_thermometer.config import Config, default_config


def test_default_config_has_documented_defaults():
    c = default_config()
    assert c.window_default_days == 7
    assert c.source_credibility == {"official": 1.0, "news": 0.8, "industry": 0.6, "social": 0.4}
    assert c.recency_decay_lambda == 1.5
    assert c.s_curve_k == 2.0
    assert c.extreme_p10 == 20.0
    assert c.extreme_p90 == 80.0
    assert c.dispersion_risk_threshold == 0.25
    assert c.min_sample_n == 5
    assert c.source_skew_penalty_threshold == 0.7
    assert c.dedup_jaccard_threshold == 0.8
    assert c.dedup_shingle_k == 4
    assert c.retry_backoff_seconds == (1, 2, 4)
    assert c.cache_ttl_seconds == 600
    assert c.llm_provider == "zhipu"
    assert c.llm_model == "glm-4.6"
    assert c.llm_api_key_env == "ZHIPUAI_API_KEY"
    assert c.llm_batch_token_budget == 6000
    assert c.llm_max_retries == 2
    assert c.llm_temperature == 0.1


def test_config_instances_have_independent_mutable_defaults():
    a, b = default_config(), default_config()
    a.source_credibility["social"] = 0.99
    assert b.source_credibility["social"] == 0.4  # 不共享引用
```

- [ ] **Step 4: 运行测试，确认失败**

Run: `python -m pytest tests/unit/test_config.py -v`
Expected: FAIL（`ModuleNotFoundError: No module named 'sentiment_thermometer.config'`）。

- [ ] **Step 5: 实现 `sentiment_thermometer/config.py`**

```python
from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class Config:
    # 时间窗
    window_default_days: int = 7
    # 信源可信度（source_type -> 权重）
    source_credibility: dict[str, float] = field(
        default_factory=lambda: {"official": 1.0, "news": 0.8, "industry": 0.6, "social": 0.4}
    )
    # 时效衰减（指数），age_fraction=age/window_days
    recency_decay_lambda: float = 1.5
    # 校准：S 曲线
    s_curve_k: float = 2.0
    # 极端阈值（v1 启发式静态基线，作用于 0-100 的 level）
    extreme_p10: float = 20.0
    extreme_p90: float = 80.0
    dispersion_risk_threshold: float = 0.25
    # 置信度
    min_sample_n: int = 5
    source_skew_penalty_threshold: float = 0.7
    # 预处理/去重
    dedup_jaccard_threshold: float = 0.8
    dedup_shingle_k: int = 4
    # 重试/缓存
    retry_backoff_seconds: tuple[int, ...] = (1, 2, 4)
    cache_ttl_seconds: int = 600
    # LLM
    llm_provider: str = "zhipu"
    llm_model: str = "glm-4.6"
    llm_api_key_env: str = "ZHIPUAI_API_KEY"
    llm_batch_token_budget: int = 6000
    llm_max_retries: int = 2
    llm_temperature: float = 0.1


def default_config() -> Config:
    return Config()
```

- [ ] **Step 6: 运行测试，确认通过**

Run: `python -m pytest tests/unit/test_config.py -v`
Expected: PASS（2 passed）。

- [ ] **Step 7: 写 `tests/conftest.py`（全局 fixture）**

```python
import pytest
from datetime import datetime
from sentiment_thermometer.config import Config, default_config


@pytest.fixture
def as_of() -> datetime:
    return datetime(2026, 7, 7, 12, 0, 0)


@pytest.fixture
def cfg() -> Config:
    return default_config()
```

- [ ] **Step 8: 全量测试 + 提交**

Run: `python -m pytest -q`
Expected: PASS（2 passed）。
```bash
git add pyproject.toml .gitignore sentiment_thermometer/__init__.py sentiment_thermometer/config.py tests/__init__.py tests/conftest.py tests/unit/__init__.py tests/unit/test_config.py
git commit -m "feat: scaffold package, pyproject, Config defaults (T1)"
```

---

### Task 2: 类型契约 `models.py`

**Files:**
- Create: `sentiment_thermometer/models.py`
- Test: `tests/unit/test_models.py`

**Interfaces:**
- Produces: 枚举 `EventType`、`Theme`（str Enum）；`RawItem`、`ScoredItem`、`Context`、`ExtremeFlag`、`Confidence`、`CalibrationNote`、`ThemeReading`、`Temperature`（均 `@dataclass(frozen=True)`，除 `RawItem.raw_meta` 可变 dict 外字段皆不可变）。`make_raw_item(...)`、`make_scored_item(...)` 工厂（含范围裁剪）。

- [ ] **Step 1: 写失败测试 `tests/unit/test_models.py`**

```python
from datetime import datetime
import pytest
from sentiment_thermometer.models import (
    RawItem, ScoredItem, Temperature, ExtremeFlag, Confidence, CalibrationNote,
    ThemeReading, Context, EventType, Theme, make_raw_item, make_scored_item,
)


def test_make_raw_item_clips_and_builds():
    r = make_raw_item(
        title="净利润同比下降", text="公司净利润同比下降20%", url="http://x/1",
        source_type="news", source_name="东方财富网", timestamp=datetime(2026, 7, 6),
        lang="zh", raw_meta={"k": "v"},
    )
    assert r.title == "净利润同比下降"
    assert isinstance(r, RawItem)
    assert r.raw_meta == {"k": "v"}


def test_make_scored_item_clips_ranges():
    s = make_scored_item(
        raw=__import__("sentiment_thermometer.models", fromlist=["RawItem"]).RawItem(
            title="t", text="t", url="u", source_type="news", source_name="n",
            timestamp=datetime(2026, 7, 6), lang="zh", raw_meta={},
        ),
        sentiment=5.0, materiality=2.0, event_type=EventType.REGULATORY,
        theme=Theme.FINANCIALS, entities_mentioned=["X"], summary="s", confidence=9.0,
    )
    assert s.sentiment == 1.0      # 裁剪到 [-1, 1]
    assert s.materiality == 1.0    # 裁剪到 [0, 1]
    assert s.confidence == 1.0     # 裁剪到 [0, 1]


def test_temperature_is_frozen():
    t = Temperature(
        entity=None, window=None, level=50.0, dispersion=0.1, themes=[],
        extreme=None, confidence=Confidence(sample_n=0, source_type_count=0,
            source_skew=0.0, window_completeness=1.0, completeness="low", discount_note=None),
        calibration=CalibrationNote(method="heuristic_sigmoid_v1", s_curve_k=2.0,
            extreme_method="static_percentile_20_80", p10=20.0, p90=80.0, known_limits=[]),
        context=None, generated_at=datetime(2026, 7, 7), meta={},
    )
    with pytest.raises(Exception):
        t.level = 99  # frozen dataclass 不可变
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/test_models.py -v`
Expected: FAIL（`ModuleNotFoundError`）。

- [ ] **Step 3: 实现 `sentiment_thermometer/models.py`**

```python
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
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `python -m pytest tests/unit/test_models.py -v`
Expected: PASS（3 passed）。

- [ ] **Step 5: 提交**

```bash
git add sentiment_thermometer/models.py tests/unit/test_models.py
git commit -m "feat: type contracts RawItem/ScoredItem/Temperature + enums (T2)"
```

### Task 3: 实体与时间窗 `entity.py`

**Files:**
- Create: `sentiment_thermometer/entity.py`
- Test: `tests/unit/test_entity.py`

**Interfaces:**
- Produces: `Entity(kind, ref, market)`、`TimeWindow(days, end=None)`、`SourceQuery(source_key, source_type, entity_ref)`（均 frozen dataclass）；`resolve(entity, window, as_of, cfg) -> list[SourceQuery]`；常量 `STOCK_CN_SOURCES`。
- Consumes: `Config`（T1）。后续 `adapters/fetch.py`（T10）按 `SourceQuery.source_key` 路由到适配器；`api.read()`（T18）调用 `resolve`。

- [ ] **Step 1: 写失败测试 `tests/unit/test_entity.py`**

```python
from datetime import datetime, date
import pytest
from sentiment_thermometer.entity import Entity, TimeWindow, SourceQuery, resolve, STOCK_CN_SOURCES


def test_resolve_stock_yields_cn_source_queries():
    e = Entity(kind="stock", ref="000001.SZ", market="CN")
    qs = resolve(e, TimeWindow(days=7), as_of=datetime(2026, 7, 7, 12, 0), cfg=None)
    assert len(qs) == len(STOCK_CN_SOURCES)
    keys = {q.source_key for q in qs}
    assert keys == {k for k, _ in STOCK_CN_SOURCES}
    assert all(q.entity_ref == "000001.SZ" for q in qs)


def test_resolve_sector_not_implemented():
    e = Entity(kind="sector", ref="BK0001", market="CN")
    with pytest.raises(NotImplementedError):
        resolve(e, TimeWindow(days=7), as_of=datetime(2026, 7, 7), cfg=None)


def test_time_window_dates_and_age_fraction():
    as_of = datetime(2026, 7, 7, 12, 0)
    w = TimeWindow(days=7)
    assert w.end_date(as_of.date()) == date(2026, 7, 7)
    assert w.start_date(as_of.date()) == date(2026, 6, 30)
    # 4 天前的 item => age_fraction 4/7（≈0.5714）
    item_ts = datetime(2026, 7, 3, 12, 0)
    assert abs(w.age_fraction(item_ts, as_of) - 4.0 / 7.0) < 1e-6
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/test_entity.py -v`
Expected: FAIL（`ModuleNotFoundError`）。

- [ ] **Step 3: 实现 `sentiment_thermometer/entity.py`**

```python
from __future__ import annotations
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Optional


# (source_key, advisory source_type)；适配器最终按行决定真实 source_type
STOCK_CN_SOURCES: tuple[tuple[str, str], ...] = (
    ("cn.eastmoney_news", "news"),
    ("cn.cninfo", "official"),
)


@dataclass(frozen=True)
class Entity:
    kind: str          # "stock" | "sector" | "market"
    ref: str           # stock: "000001.SZ"；sector: 板块代码；market: "A_SHARE"
    market: str        # "CN" | "US" | "KR"


@dataclass(frozen=True)
class TimeWindow:
    days: int
    end: Optional[date] = None     # None => 以 as_of 当日为终点

    def end_date(self, as_of: date) -> date:
        return self.end if self.end is not None else as_of

    def start_date(self, as_of: date) -> date:
        return self.end_date(as_of) - timedelta(days=self.days)

    def age_fraction(self, item_ts: datetime, as_of: datetime) -> float:
        span = max(self.days, 1) * 86400.0
        return max(0.0, (as_of - item_ts).total_seconds()) / span


@dataclass(frozen=True)
class SourceQuery:
    source_key: str       # e.g. "cn.eastmoney_news"
    source_type: str      # advisory: "news"|"social"|"official"
    entity_ref: str       # 原始 ref，交适配器自行解析


def resolve(entity: Entity, window: TimeWindow, as_of: datetime, cfg) -> list[SourceQuery]:
    """实体无关层不知道任何市场细节；只对 stock/market=CN 产出标准 source_key 列表。"""
    if entity.kind == "stock" and entity.market == "CN":
        return [SourceQuery(source_key=k, source_type=t, entity_ref=entity.ref)
                for k, t in STOCK_CN_SOURCES]
    if entity.kind in ("sector", "market"):
        raise NotImplementedError(f"{entity.kind} entity resolution: phase 7")
    if entity.market != "CN":
        raise NotImplementedError(f"market={entity.market} adapters: phase 7")
    raise ValueError(f"unsupported entity: {entity}")
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `python -m pytest tests/unit/test_entity.py -v`
Expected: PASS（3 passed）。

- [ ] **Step 5: 提交**

```bash
git add sentiment_thermometer/entity.py tests/unit/test_entity.py
git commit -m "feat: Entity/TimeWindow/resolve for CN stock (T3)"
```

---

## Phase 1 — 数据与适配器层

### Task 4: 适配器接口 `adapters/base.py`

**Files:**
- Create: `sentiment_thermometer/adapters/__init__.py`（空）, `sentiment_thermometer/adapters/base.py`
- Test: `tests/unit/adapters/__init__.py`（空）, `tests/unit/adapters/test_base.py`

**Interfaces:**
- Produces: `SourceAdapter` 协议（属性 `market:str`、`source_type:str`、`key:str`；方法 `fetch(entity, window, as_of) -> list[RawItem]`）；`FakeAdapter(items)`（内存实现，供 T10/T18 编排与端到端测试复用）。
- Consumes: `RawItem`（T2）、`Entity/TimeWindow`（T3）。

- [ ] **Step 1: 写失败测试 `tests/unit/adapters/test_base.py`**

```python
from datetime import datetime
from sentiment_thermometer.adapters.base import FakeAdapter, SourceAdapter
from sentiment_thermometer.entity import Entity, TimeWindow
from sentiment_thermometer.models import make_raw_item


def test_fake_adapter_returns_injected_items():
    items = [make_raw_item(title="t", text="t", url="u", source_type="news",
                           source_name="n", timestamp=datetime(2026, 7, 6), lang="zh")]
    ad = FakeAdapter(items)
    assert isinstance(ad, SourceAdapter)
    out = ad.fetch(Entity("stock", "000001.SZ", "CN"), TimeWindow(days=7),
                   datetime(2026, 7, 7))
    assert out == items


def test_fake_adapter_metadata():
    ad = FakeAdapter([], key="cn.fake", source_type="news", market="CN")
    assert ad.key == "cn.fake" and ad.source_type == "news" and ad.market == "CN"
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/adapters/test_base.py -v`
Expected: FAIL（`ModuleNotFoundError`）。

- [ ] **Step 3: 实现 `sentiment_thermometer/adapters/base.py`**

```python
from __future__ import annotations
from typing import Protocol, runtime_checkable
from sentiment_thermometer.models import RawItem


@runtime_checkable
class SourceAdapter(Protocol):
    market: str
    source_type: str
    key: str
    def fetch(self, entity, window, as_of) -> list[RawItem]: ...


class FakeAdapter:
    """内存适配器：返回构造时注入的 items，供编排/端到端测试复用。"""
    def __init__(self, items: list[RawItem], *, key: str = "fake",
                 source_type: str = "news", market: str = "CN"):
        self._items = list(items)
        self.key = key
        self.source_type = source_type
        self.market = market

    def fetch(self, entity, window, as_of) -> list[RawItem]:
        return list(self._items)
```

Create `sentiment_thermometer/adapters/__init__.py` and `tests/unit/adapters/__init__.py`（各一行 `# package marker`）。

- [ ] **Step 4: 运行测试，确认通过**

Run: `python -m pytest tests/unit/adapters/test_base.py -v`
Expected: PASS（2 passed）。

- [ ] **Step 5: 提交**

```bash
git add sentiment_thermometer/adapters/__init__.py sentiment_thermometer/adapters/base.py tests/unit/adapters/__init__.py tests/unit/adapters/test_base.py
git commit -m "feat: SourceAdapter protocol + FakeAdapter (T4)"
```

---

### Task 5: 容错与缓存 `adapters/retry.py`

**Files:**
- Create: `sentiment_thermometer/adapters/retry.py`
- Test: `tests/unit/adapters/test_retry.py`

**Interfaces:**
- Produces: `TTLCache(ttl_seconds, clock=time.time)`（`get/set`）；`with_retry(fn, *, attempts, backoff_seconds, sleep=time.sleep)`；`fetch_with_resilience(adapter, entity, window, as_of, *, cache, cache_key, backoff_seconds, sleep=time.sleep) -> list[RawItem]`（全失败走缓存兜底；成功回写缓存）。`sleep` 与 `clock` 可注入，单测零延迟。
- Consumes: `SourceAdapter`（T4）。

- [ ] **Step 1: 写失败测试 `tests/unit/adapters/test_retry.py`**

```python
import pytest
from datetime import datetime
from sentiment_thermometer.adapters.retry import TTLCache, with_retry, fetch_with_resilience
from sentiment_thermometer.adapters.base import FakeAdapter
from sentiment_thermometer.entity import Entity, TimeWindow
from sentiment_thermometer.models import make_raw_item


def test_with_retry_succeeds_after_retry():
    n = {"v": 0}; slept = []
    def fn():
        n["v"] += 1
        if n["v"] == 1:
            raise RuntimeError("boom")
        return "ok"
    out = with_retry(fn, attempts=3, backoff_seconds=(1, 2, 4), sleep=slept.append)
    assert out == "ok" and n["v"] == 2 and slept == [1]


def test_with_retry_raises_after_all_attempts():
    n = {"v": 0}; slept = []
    def fn():
        n["v"] += 1
        raise RuntimeError("x")
    with pytest.raises(RuntimeError):
        with_retry(fn, attempts=3, backoff_seconds=(0, 0, 0), sleep=slept.append)
    assert n["v"] == 3 and slept == [0, 0]


def test_ttl_cache_expiry():
    t = [0.0]
    cache = TTLCache(ttl_seconds=60, clock=lambda: t[0])
    cache.set("k", "v")
    assert cache.get("k") == "v"
    t[0] = 61.0
    assert cache.get("k") is None


def test_fetch_with_resilience_falls_back_to_cache():
    cache = TTLCache(ttl_seconds=60, clock=lambda: 0.0)
    cached = [make_raw_item(title="c", text="c", url="u", source_type="news",
                            source_name="n", timestamp=datetime(2026, 7, 6))]
    cache.set("k", cached)

    class BadAdapter:
        key = "bad"; market = "CN"; source_type = "news"
        def fetch(self, entity, window, as_of):
            raise RuntimeError("net down")

    out = fetch_with_resilience(BadAdapter(), Entity("stock", "000001.SZ", "CN"),
                                TimeWindow(days=7), datetime(2026, 7, 7),
                                cache=cache, cache_key="k",
                                backoff_seconds=(0, 0, 0), sleep=lambda s: None)
    assert out == cached


def test_fetch_with_resilience_caches_success():
    cache = TTLCache(ttl_seconds=60, clock=lambda: 0.0)
    items = [make_raw_item(title="a", text="a", url="u", source_type="news",
                           source_name="n", timestamp=datetime(2026, 7, 6))]
    fetch_with_resilience(FakeAdapter(items), Entity("stock", "000001.SZ", "CN"),
                          TimeWindow(days=7), datetime(2026, 7, 7),
                          cache=cache, cache_key="k",
                          backoff_seconds=(0, 0, 0), sleep=lambda s: None)
    assert cache.get("k") == items
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/adapters/test_retry.py -v`
Expected: FAIL（`ModuleNotFoundError`）。

- [ ] **Step 3: 实现 `sentiment_thermometer/adapters/retry.py`**

```python
from __future__ import annotations
import time
from typing import Callable
from sentiment_thermometer.models import RawItem


class TTLCache:
    def __init__(self, ttl_seconds: float, clock: Callable[[], float] = time.time):
        self._ttl = ttl_seconds
        self._clock = clock
        self._store: dict[str, tuple[float, object]] = {}

    def get(self, key: str):
        rec = self._store.get(key)
        if rec is None:
            return None
        ts, val = rec
        if self._clock() - ts > self._ttl:
            self._store.pop(key, None)
            return None
        return val

    def set(self, key: str, value) -> None:
        self._store[key] = (self._clock(), value)


def with_retry(fn: Callable, *, attempts: int, backoff_seconds, sleep=time.sleep):
    last_exc = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 — 免费源任何异常都重试
            last_exc = e
            if i < attempts - 1:
                delay = backoff_seconds[i] if i < len(backoff_seconds) else backoff_seconds[-1]
                sleep(delay)
    assert last_exc is not None
    raise last_exc


def fetch_with_resilience(adapter, entity, window, as_of, *,
                          cache: TTLCache, cache_key: str,
                          backoff_seconds, sleep=time.sleep) -> list[RawItem]:
    try:
        items = with_retry(
            lambda: adapter.fetch(entity, window, as_of),
            attempts=len(backoff_seconds) if len(backoff_seconds) > 0 else 1,
            backoff_seconds=backoff_seconds, sleep=sleep,
        )
        cache.set(cache_key, items)
        return items
    except Exception:
        cached = cache.get(cache_key)
        return cached if cached is not None else []
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `python -m pytest tests/unit/adapters/test_retry.py -v`
Expected: PASS（4 passed）。

- [ ] **Step 5: 提交**

```bash
git add sentiment_thermometer/adapters/retry.py tests/unit/adapters/test_retry.py
git commit -m "feat: TTLCache + with_retry + resilient fetch w/ cache fallback (T5)"
```

---

### Task 6: 文本归一化 `prep/normalize.py`

**Files:**
- Create: `sentiment_thermometer/prep/__init__.py`（空）, `sentiment_thermometer/prep/normalize.py`
- Test: `tests/unit/prep/__init__.py`（空）, `tests/unit/prep/test_normalize.py`

**Interfaces:**
- Produces: `normalize_text(text: str) -> str`（全角→半角 + 折叠空白 + strip）；`normalize_items(items: list[RawItem]) -> list[RawItem]`（返回新 RawItem，title/text 归一化，其余原样）。
- Consumes: `RawItem`（T2）。

- [ ] **Step 1: 写失败测试 `tests/unit/prep/test_normalize.py`**

```python
from datetime import datetime
from sentiment_thermometer.prep.normalize import normalize_text, normalize_items
from sentiment_thermometer.models import make_raw_item


def test_normalize_fullwidth_and_whitespace():
    assert normalize_text("  业绩大增５０％ ， 如期。\n ") == "业绩大增50%, 如期."


def test_normalize_empty():
    assert normalize_text("") == "" and normalize_text(None) == ""


def test_normalize_items_returns_cleaned_copies():
    src = make_raw_item(title="  标题１ ", text="  正文\t１２３ ",
                        url="u", source_type="news", source_name="n",
                        timestamp=datetime(2026, 7, 6))
    out = normalize_items([src])
    assert len(out) == 1
    assert out[0].title == "标题1"
    assert out[0].text == "正文 123"
    assert out[0].url == "u"  # 其余字段不变
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/prep/test_normalize.py -v`
Expected: FAIL（`ModuleNotFoundError`）。

- [ ] **Step 3: 实现 `sentiment_thermometer/prep/normalize.py`**

```python
from __future__ import annotations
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
    text = str(text).translate(_TABLE)
    text = re.sub(r"\s+([,.])", r"\1", text)   # 去标点前空格，满足 test 的洁净输出预期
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
```

Create `sentiment_thermometer/prep/__init__.py` 与 `tests/unit/prep/__init__.py`（各一行 `# package marker`）。

- [ ] **Step 4: 运行测试，确认通过**

Run: `python -m pytest tests/unit/prep/test_normalize.py -v`
Expected: PASS（3 passed）。

- [ ] **Step 5: 提交**

```bash
git add sentiment_thermometer/prep/__init__.py sentiment_thermometer/prep/normalize.py tests/unit/prep/__init__.py tests/unit/prep/test_normalize.py
git commit -m "feat: text normalization (fullwidth->halfwidth, collapse ws) (T6)"
```

---

### Task 7: 标题近邻去重 `prep/dedup.py`

**Files:**
- Create: `sentiment_thermometer/prep/dedup.py`
- Test: `tests/unit/prep/test_dedup.py`

**Interfaces:**
- Produces: `shingles(text, k) -> frozenset[str]`；`jaccard(a, b) -> float`；`dedup_items(items, *, jaccard_threshold=0.8, k=4) -> list[RawItem]`（保序保留首个、丢弃与已保留集合任一标题 Jaccard≥阈值的后续项；标题为空视为唯一不参与去重）。
- Consumes: `RawItem`（T2）。

- [ ] **Step 1: 写失败测试 `tests/unit/prep/test_dedup.py`**

```python
from datetime import datetime
from sentiment_thermometer.prep.dedup import shingles, jaccard, dedup_items
from sentiment_thermometer.models import make_raw_item


def _item(title):
    return make_raw_item(title=title, text=title, url="u", source_type="news",
                         source_name="n", timestamp=datetime(2026, 7, 6))


def test_shingles_and_jaccard():
    assert shingles("业绩大增50", 4) == frozenset({"业绩大增", "绩大增5", "大增50"})
    assert jaccard(shingles("业绩大增50", 4), shingles("业绩大增50", 4)) == 1.0
    assert jaccard(frozenset(), frozenset()) == 0.0


def test_dedup_removes_exact_and_near_duplicates():
    items = [
        _item("平安银行上半年净利润同比增长20%"),
        _item("平安银行上半年净利润同比增长20%"),               # 精确重复
        _item("【转载】平安银行上半年净利润同比增长20%"),        # 近邻转载
        _item("某公司被立案调查"),                              # 不同事件
    ]
    out = dedup_items(items, jaccard_threshold=0.75, k=4)
    titles = [x.title for x in out]
    assert titles == ["平安银行上半年净利润同比增长20%", "某公司被立案调查"]


def test_dedup_empty_titles_are_kept():
    items = [_item(""), _item(""), _item("唯一标题")]
    out = dedup_items(items, jaccard_threshold=0.8, k=4)
    assert len(out) == 3  # 空标题不参与去重，各自保留


def test_dedup_empty_list():
    assert dedup_items([]) == []
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/prep/test_dedup.py -v`
Expected: FAIL（`ModuleNotFoundError`）。

- [ ] **Step 3: 实现 `sentiment_thermometer/prep/dedup.py`**

```python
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
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `python -m pytest tests/unit/prep/test_dedup.py -v`
Expected: PASS（4 passed）。

- [ ] **Step 5: 提交**

```bash
git add sentiment_thermometer/prep/dedup.py tests/unit/prep/test_dedup.py
git commit -m "feat: title near-dup dedup via shingles+Jaccard (T7)"
```

### Task 8: 东财新闻适配器 `adapters/cn/_columns.py` + `eastmoney_news.py`

**Files:**
- Create: `sentiment_thermometer/adapters/cn/__init__.py`（空）, `sentiment_thermometer/adapters/cn/_columns.py`, `sentiment_thermometer/adapters/cn/eastmoney_news.py`
- Test: `tests/unit/adapters/cn/__init__.py`（空）, `tests/unit/adapters/cn/test_columns.py`, `tests/unit/adapters/cn/test_eastmoney_news.py`

**Interfaces:**
- Produces: `_columns.parse_cn_ref(ref) -> (code, market_cn)`、`_columns.pick(row, candidates, default="")`；候选列名常量 `NEWS_*`；`EastmoneyNewsAdapter`（`market="CN"`、`source_type="news"`、`key="cn.eastmoney_news"`；`__init__(fetcher=None)`；`fetch(entity, window, as_of)`）。`fetcher` 为 `Callable[[code], DataFrame]`，默认调 `ak.stock_news_em(symbol=code)`，测试注入假 fetcher 返回 `pandas.DataFrame`。每行按 `文章来源` 分类 `source_type` ∈ {`news`,`social`}。
- Consumes: `RawItem`（T2）、`Entity/TimeWindow`（T3）、`SourceAdapter`（T4）。

- [ ] **Step 1: 写失败测试 `tests/unit/adapters/cn/test_columns.py`**

```python
from sentiment_thermometer.adapters.cn._columns import parse_cn_ref, pick


def test_parse_cn_ref():
    assert parse_cn_ref("000001.SZ") == ("000001", "深证")
    assert parse_cn_ref("600000.SH") == ("600000", "沪证")
    assert parse_cn_ref("430047.BJ") == ("430047", "北证")
    assert parse_cn_ref("000001") == ("000001", "深证")  # 无后缀默认深证


def test_pick_first_matching_candidate():
    row = {"新闻标题": "A", "内容": "B"}
    assert pick(row, ["新闻标题", "标题"]) == "A"
    assert pick(row, ["新闻内容", "内容"]) == "B"
    assert pick(row, ["不存在"], default="x") == "x"
```

- [ ] **Step 2: 写失败测试 `tests/unit/adapters/cn/test_eastmoney_news.py`**

```python
from datetime import datetime
import pandas as pd
from sentiment_thermometer.adapters.cn.eastmoney_news import EastmoneyNewsAdapter
from sentiment_thermometer.entity import Entity, TimeWindow


def _df(rows):
    return pd.DataFrame(rows)


def test_fetch_maps_rows_and_classifies_source():
    rows = [
        {"新闻标题": "净利润大增", "新闻内容": "公司净利润同比增长30%",
         "发布时间": "2026-07-06 10:00:00", "文章来源": "东方财富网", "新闻链接": "http://a"},
        {"新闻标题": "散户热议", "新闻内容": "股吧讨论热烈",
         "发布时间": "2026-07-06 11:00:00", "文章来源": "股吧", "新闻链接": "http://b"},
        {"新闻标题": "过期新闻", "新闻内容": "x",
         "发布时间": "2026-06-01 09:00:00", "文章来源": "新华财经", "新闻链接": "http://c"},
    ]
    ad = EastmoneyNewsAdapter(fetcher=lambda code: _df(rows))
    out = ad.fetch(Entity("stock", "000001.SZ", "CN"), TimeWindow(days=7),
                   datetime(2026, 7, 7, 12, 0))
    # 过期那条（6-01）落在 7 天窗外被过滤
    assert [x.title for x in out] == ["净利润大增", "散户热议"]
    assert out[0].source_type == "news"
    assert out[1].source_type == "social"
    assert out[0].timestamp == datetime(2026, 7, 6, 10, 0, 0)
    assert out[0].url == "http://a"


def test_fetch_handles_unparseable_time():
    rows = [{"新闻标题": "坏时间", "内容": "x", "发布时间": "不是日期", "文章来源": "n"}]
    ad = EastmoneyNewsAdapter(fetcher=lambda code: _df(rows))
    out = ad.fetch(Entity("stock", "000001.SZ", "CN"), TimeWindow(days=30),
                   datetime(2026, 7, 7))
    assert out == []  # 时间解析失败 -> 跳过


def test_key_and_metadata():
    ad = EastmoneyNewsAdapter(fetcher=lambda code: _df([]))
    assert ad.key == "cn.eastmoney_news" and ad.market == "CN" and ad.source_type == "news"
```

- [ ] **Step 3: 运行测试，确认失败**

Run: `python -m pytest tests/unit/adapters/cn/ -v`
Expected: FAIL（`ModuleNotFoundError`）。

- [ ] **Step 4: 实现 `sentiment_thermometer/adapters/cn/_columns.py`**

```python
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
```

- [ ] **Step 5: 实现 `sentiment_thermometer/adapters/cn/eastmoney_news.py`**

```python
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
```

Create `sentiment_thermometer/adapters/cn/__init__.py` 与 `tests/unit/adapters/cn/__init__.py`（各一行 `# package marker`）。

- [ ] **Step 6: 运行测试，确认通过**

Run: `python -m pytest tests/unit/adapters/cn/ -v`
Expected: PASS（5 passed）。

- [ ] **Step 7: 联网核对真实列名（一次性人工核对，非单测）**

在你的有网环境运行（非沙箱）：
```bash
python -c "import akshare as ak; df=ak.stock_news_em(symbol='000001'); print(list(df.columns))"
```
核对返回列名是否已被 `NEWS_TITLE/NEWS_CONTENT/NEWS_TIME/NEWS_SOURCE/NEWS_URL` 候选覆盖；若 akshare 改名，把新列名加入对应候选列表（这正是「多候选映射」的目的）。

- [ ] **Step 8: 提交**

```bash
git add sentiment_thermometer/adapters/cn/__init__.py sentiment_thermometer/adapters/cn/_columns.py sentiment_thermometer/adapters/cn/eastmoney_news.py tests/unit/adapters/cn/__init__.py tests/unit/adapters/cn/test_columns.py tests/unit/adapters/cn/test_eastmoney_news.py
git commit -m "feat: eastmoney_news adapter (stock_news_em) w/ row-level source classification (T8)"
```

---

### Task 9: 巨潮公告适配器 `adapters/cn/cninfo.py`

**Files:**
- Create: `sentiment_thermometer/adapters/cn/cninfo.py`
- Test: `tests/unit/adapters/cn/test_cninfo.py`

**Interfaces:**
- Produces: `CninfoAdapter`（`market="CN"`、`source_type="official"`、`key="cn.cninfo"`；`__init__(fetcher=None)`；`fetch(entity, window, as_over)`）。`fetcher` 为 `Callable[[code, market_cn, start_YYYYMMDD, end_YYYYMMDD], DataFrame]`，默认调 `ak.stock_zh_a_disclosure_report_cninfo(...)`。所有条目 `source_type="official"`。
- Consumes: `_columns.parse_cn_ref/pick/parse_time`（T8）、`RawItem`（T2）、`Entity/TimeWindow`（T3）。

- [ ] **Step 1: 写失败测试 `tests/unit/adapters/cn/test_cninfo.py`**

```python
from datetime import datetime
import pandas as pd
from sentiment_thermometer.adapters.cn.cninfo import CninfoAdapter
from sentiment_thermometer.entity import Entity, TimeWindow


def test_cninfo_fetcher_receives_code_market_daterange():
    seen = {}
    def fake(code, market, start, end):
        seen.update(code=code, market=market, start=start, end=end)
        return pd.DataFrame([{"公告标题": "关于收到立案调查通知的公告",
                              "公告时间": "2026-07-05 09:30:00"}])
    ad = CninfoAdapter(fetcher=fake)
    out = ad.fetch(Entity("stock", "000001.SZ", "CN"), TimeWindow(days=7),
                   datetime(2026, 7, 7, 12, 0))
    assert seen == {"code": "000001", "market": "深证", "start": "20260630", "end": "20260707"}
    assert len(out) == 1
    assert out[0].title.startswith("关于收到立案调查")
    assert out[0].source_type == "official"
    assert out[0].source_name == "巨潮资讯"


def test_cninfo_uses_sh_market_for_sh_ref():
    seen = {}
    def fake(code, market, start, end):
        seen["market"] = market
        return pd.DataFrame([])
    ad = CninfoAdapter(fetcher=fake)
    ad.fetch(Entity("stock", "600000.SH", "CN"), TimeWindow(days=7),
             datetime(2026, 7, 7, 12, 0))
    assert seen["market"] == "沪证"
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/adapters/cn/test_cninfo.py -v`
Expected: FAIL（`ModuleNotFoundError`）。

- [ ] **Step 3: 实现 `sentiment_thermometer/adapters/cn/cninfo.py`**

```python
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
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `python -m pytest tests/unit/adapters/cn/test_cninfo.py -v`
Expected: PASS（2 passed）。

- [ ] **Step 5: 提交**

```bash
git add sentiment_thermometer/adapters/cn/cninfo.py tests/unit/adapters/cn/test_cninfo.py
git commit -m "feat: cninfo official disclosure adapter (T9)"
```

---

### Task 10: 抓取编排 `adapters/fetch.py`

**Files:**
- Create: `sentiment_thermometer/adapters/fetch.py`
- Test: `tests/unit/adapters/test_fetch.py`

**Interfaces:**
- Produces: `default_registry() -> dict[str, SourceAdapter]`；`cache_key(source_key, entity_ref, window, as_of) -> str`；`fetch_all(entity, queries, window, as_of, *, registry, cache, cfg, sleep=time.sleep) -> list[RawItem]`（逐查询路由到适配器，用 `fetch_with_resilience` 包重试+缓存；未知 key 跳过）。
- Consumes: `SourceQuery`（T3）、`SourceAdapter/FakeAdapter`（T4）、`fetch_with_resilience/TTLCache`（T5）、`EastmoneyNewsAdapter/CninfoAdapter`（T8/T9）、`Config`（T1）。

- [ ] **Step 1: 写失败测试 `tests/unit/adapters/test_fetch.py`**

```python
from datetime import datetime
from sentiment_thermometer.adapters.fetch import default_registry, cache_key, fetch_all
from sentiment_thermometer.adapters.base import FakeAdapter
from sentiment_thermometer.adapters.retry import TTLCache
from sentiment_thermometer.entity import Entity, TimeWindow, SourceQuery
from sentiment_thermometer.models import make_raw_item
from sentiment_thermometer.config import default_config


def test_default_registry_has_cn_sources():
    reg = default_registry()
    assert "cn.eastmoney_news" in reg and "cn.cninfo" in reg


def test_fetch_all_routes_and_concatenates():
    a = make_raw_item(title="a", text="a", url="u", source_type="news",
                      source_name="n", timestamp=datetime(2026, 7, 6))
    b = make_raw_item(title="b", text="b", url="u", source_type="official",
                      source_name="巨潮", timestamp=datetime(2026, 7, 6))
    registry = {
        "cn.eastmoney_news": FakeAdapter([a], key="cn.eastmoney_news"),
        "cn.cninfo": FakeAdapter([b], key="cn.cninfo"),
        "cn.unknown": FakeAdapter([], key="cn.unknown"),
    }
    queries = [SourceQuery("cn.eastmoney_news", "news", "000001.SZ"),
               SourceQuery("cn.cninfo", "official", "000001.SZ"),
               SourceQuery("cn.not_registered", "news", "000001.SZ")]
    cache = TTLCache(ttl_seconds=60, clock=lambda: 0.0)
    out = fetch_all(Entity("stock", "000001.SZ", "CN"), queries, TimeWindow(days=7),
                    datetime(2026, 7, 7), registry=registry, cache=cache,
                    cfg=default_config(), sleep=lambda s: None)
    assert [x.title for x in out] == ["a", "b"]  # 未注册 key 被跳过


def test_cache_key_is_deterministic():
    k1 = cache_key("cn.eastmoney_news", "000001.SZ", TimeWindow(days=7),
                   datetime(2026, 7, 7, 12, 0))
    k2 = cache_key("cn.eastmoney_news", "000001.SZ", TimeWindow(days=7),
                   datetime(2026, 7, 7, 9, 0))
    assert k1 == k2  # 同 entity/window/天 -> 同 key（as_of 时分秒不影响）
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/adapters/test_fetch.py -v`
Expected: FAIL（`ModuleNotFoundError`）。

- [ ] **Step 3: 实现 `sentiment_thermometer/adapters/fetch.py`**

```python
from __future__ import annotations
import time
from sentiment_thermometer.adapters.base import SourceAdapter
from sentiment_thermometer.adapters.retry import TTLCache, fetch_with_resilience
from sentiment_thermometer.adapters.cn.eastmoney_news import EastmoneyNewsAdapter
from sentiment_thermometer.adapters.cn.cninfo import CninfoAdapter
from sentiment_thermometer.models import RawItem


def default_registry() -> dict[str, SourceAdapter]:
    return {
        "cn.eastmoney_news": EastmoneyNewsAdapter(),
        "cn.cninfo": CninfoAdapter(),
    }


def cache_key(source_key: str, entity_ref: str, window, as_of) -> str:
    end = window.end_date(as_of.date()).isoformat()
    return f"{source_key}|{entity_ref}|{window.days}|{end}"


def fetch_all(entity, queries, window, as_of, *,
              registry: dict[str, SourceAdapter], cache: TTLCache, cfg,
              sleep=time.sleep) -> list[RawItem]:
    out: list[RawItem] = []
    for q in queries:
        adapter = registry.get(q.source_key)
        if adapter is None:
            continue
        key = cache_key(q.source_key, entity.ref, window, as_of)
        items = fetch_with_resilience(
            adapter, entity, window, as_of,
            cache=cache, cache_key=key,
            backoff_seconds=cfg.retry_backoff_seconds, sleep=sleep,
        )
        out.extend(items)
    return out
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `python -m pytest tests/unit/adapters/test_fetch.py -v`
Expected: PASS（3 passed）。

- [ ] **Step 5: 全量回归 + 提交**

Run: `python -m pytest -q`
Expected: PASS（Phase 1 全绿）。
```bash
git add sentiment_thermometer/adapters/fetch.py tests/unit/adapters/test_fetch.py
git commit -m "feat: fetch_all orchestration with registry + resilient cache (T10)"
```

---

## Phase 2 — LLM 打分层

### Task 11: 结构化输出契约 `scoring/schema.py`

**Files:**
- Create: `sentiment_thermometer/scoring/__init__.py`（空）, `sentiment_thermometer/scoring/schema.py`
- Test: `tests/unit/scoring/__init__.py`（空）, `tests/unit/scoring/test_schema.py`

**Interfaces:**
- Produces: Pydantic v2 模型 `ItemScore`（`index:int>=0, sentiment:[-1,1], materiality:[0,1], event_type:EventType, theme:Theme, entities_mentioned:list[str], summary:str, confidence:[0,1]`）、`BatchScore(items:list[ItemScore])`。
- Consumes: `models.EventType/Theme`（T2）。

- [ ] **Step 1: 写失败测试 `tests/unit/scoring/test_schema.py`**

```python
import pytest
from pydantic import ValidationError
from sentiment_thermometer.scoring.schema import ItemScore, BatchScore


def test_parse_valid_item():
    it = ItemScore.model_validate({
        "index": 0, "sentiment": 0.8, "materiality": 0.9,
        "event_type": "earnings", "theme": "financials",
        "entities_mentioned": ["平安银行"], "summary": "业绩大增",
        "confidence": 0.9,
    })
    assert it.sentiment == 0.8 and it.theme.value == "financials"


def test_reject_out_of_range_sentiment():
    with pytest.raises(ValidationError):
        ItemScore.model_validate({
            "index": 0, "sentiment": 5.0, "materiality": 0.5,
            "event_type": "earnings", "theme": "financials", "confidence": 0.5,
        })


def test_reject_unknown_event_type():
    with pytest.raises(ValidationError):
        ItemScore.model_validate({
            "index": 0, "sentiment": 0.0, "materiality": 0.5,
            "event_type": "made_up", "theme": "financials", "confidence": 0.5,
        })


def test_batch_score_validates_list():
    b = BatchScore.model_validate({"items": [
        {"index": 0, "sentiment": 0.1, "materiality": 0.2, "event_type": "macro",
         "theme": "market", "confidence": 0.5},
    ]})
    assert len(b.items) == 1
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/scoring/test_schema.py -v`
Expected: FAIL（`ModuleNotFoundError`）。

- [ ] **Step 3: 实现 `sentiment_thermometer/scoring/schema.py`**

```python
from __future__ import annotations
from pydantic import BaseModel, Field
from sentiment_thermometer.models import EventType, Theme


class ItemScore(BaseModel):
    index: int = Field(ge=0)
    sentiment: float = Field(ge=-1.0, le=1.0)
    materiality: float = Field(ge=0.0, le=1.0)
    event_type: EventType
    theme: Theme
    entities_mentioned: list[str] = Field(default_factory=list)
    summary: str = ""
    confidence: float = Field(ge=0.0, le=1.0)


class BatchScore(BaseModel):
    items: list[ItemScore]
```

Create `sentiment_thermometer/scoring/__init__.py` 与 `tests/unit/scoring/__init__.py`（各一行 `# package marker`）。

- [ ] **Step 4: 运行测试，确认通过**

Run: `python -m pytest tests/unit/scoring/test_schema.py -v`
Expected: PASS（4 passed）。

- [ ] **Step 5: 提交**

```bash
git add sentiment_thermometer/scoring/__init__.py sentiment_thermometer/scoring/schema.py tests/unit/scoring/__init__.py tests/unit/scoring/test_schema.py
git commit -m "feat: pydantic structured-output contract ItemScore/BatchScore (T11)"
```

---

### Task 12: Prompt 构造 `scoring/prompt.py`

**Files:**
- Create: `sentiment_thermometer/scoring/prompt.py`
- Test: `tests/unit/scoring/test_prompt.py`

**Interfaces:**
- Produces: `build_messages(items: list[RawItem], entity: Entity) -> list[dict]`（返回 `[{"role":"system",...}, {"role":"user",...}]`；system 含角色定义、防偏约束「新闻多已被定价，只描述情绪状态、不输出买卖建议」、JSON 输出契约；user 含每个 item 的 `index/source_type/text`）。
- Consumes: `RawItem`（T2）、`Entity`（T3）。

- [ ] **Step 1: 写失败测试 `tests/unit/scoring/test_prompt.py`**

```python
from datetime import datetime
from sentiment_thermometer.scoring.prompt import build_messages, SYSTEM_PROMPT, JSON_CONTRACT
from sentiment_thermometer.models import make_raw_item
from sentiment_thermometer.entity import Entity


def _items():
    return [
        make_raw_item(title="t1", text="净利润同比下降20%", url="u", source_type="news",
                      source_name="n", timestamp=datetime(2026, 7, 6)),
        make_raw_item(title="t2", text="股吧热议", url="u", source_type="social",
                      source_name="股吧", timestamp=datetime(2026, 7, 6)),
    ]


def test_build_messages_structure_and_content():
    msgs = build_messages(_items(), Entity("stock", "000001.SZ", "CN"))
    assert msgs[0]["role"] == "system" and msgs[1]["role"] == "user"
    sys_text = msgs[0]["content"]
    assert "不输出买卖建议" in sys_text
    assert "金融舆情分析师" in sys_text
    user_text = msgs[1]["content"]
    assert "净利润同比下降20%" in user_text
    assert "股吧热议" in user_text
    assert "social" in user_text and "news" in user_text


def test_items_are_indexed_in_order():
    msgs = build_messages(_items(), Entity("stock", "000001.SZ", "CN"))
    user_text = msgs[1]["content"]
    assert user_text.index("净利润同比下降20%") < user_text.index("股吧热议")


def test_contract_mentions_required_fields():
    for field in ("sentiment", "materiality", "event_type", "theme", "summary", "index"):
        assert field in JSON_CONTRACT
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/scoring/test_prompt.py -v`
Expected: FAIL（`ModuleNotFoundError`）。

- [ ] **Step 3: 实现 `sentiment_thermometer/scoring/prompt.py`**

```python
from __future__ import annotations
from sentiment_thermometer.models import RawItem


SYSTEM_PROMPT = (
    "你是资深金融舆情分析师。对每条给定文本判断：情绪(sentiment ∈ [-1,1]：利空到利好)、"
    "市场冲击力(materiality ∈ [0,1]，重大事件主导)、事件类型(event_type)、主题(theme)、"
    "涉及实体、一句话摘要、模型自评置信(confidence ∈ [0,1])。\n"
    "关键约束：新闻多已被市场定价；顶部利好、底部利空需警惕反向；极端情绪常为反向指标。"
    "你只描述情绪状态与事件属性，绝不输出买卖建议或投资行动。\n"
    "区分陷阱：如「利好但低于预期」「净利润同比下降」「被立案调查」应判为利空；"
    "「业绩大增」「获大订单」应判为利好。"
)


JSON_CONTRACT = (
    "严格输出 JSON，结构为："
    '{"items":[{"index":int,"sentiment":float,"materiality":float,'
    '"event_type":"earnings|regulatory|management|product|ma|macro|other",'
    '"theme":"operations|financials|market|competition|product|technology",'
    '"entities_mentioned":[string],"summary":string,"confidence":float}]}。'
    "items 的数量与顺序必须与输入条数一一对应，index 从 0 起。不要输出 JSON 以外的文字。"
)


def build_messages(items: list[RawItem], entity) -> list[dict]:
    lines = ["待分析条目（实体: %s %s）：" % (entity.kind, entity.ref)]
    for i, it in enumerate(items):
        lines.append("[%d] source_type=%s | %s" % (i, it.source_type, (it.text or it.title)))
    user_text = "\n".join(lines)
    return [
        {"role": "system", "content": "\n".join([SYSTEM_PROMPT, JSON_CONTRACT])},
        {"role": "user", "content": user_text},
    ]
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `python -m pytest tests/unit/scoring/test_prompt.py -v`
Expected: PASS（3 passed）。

- [ ] **Step 5: 提交**

```bash
git add sentiment_thermometer/scoring/prompt.py tests/unit/scoring/test_prompt.py
git commit -m "feat: prompt builder with anti-buy/sell constraint + JSON contract (T12)"
```

### Task 13: LLM 客户端 `scoring/llm_client.py`

**Files:**
- Create: `sentiment_thermometer/scoring/llm_client.py`
- Test: `tests/unit/scoring/test_llm_client.py`

**Interfaces:**
- Produces: `LLMClient` 协议（`complete_json(messages, schema_hint, *, max_retries) -> dict`）；`ZhipuLLMClient(api_key, model="glm-4.6", temperature=0.1, base_url=None)`（懒加载 `zhipuai` SDK；`_call(messages, response_format)->str` 可被 monkeypatch；`complete_json` 解析 JSON、失败重试）；`FakeLLMClient(payload)`（返回固定 dict，记 `calls`）。**不要求安装 zhipuai 也能跑单测**（通过注入 `sys.modules["zhipuai"]`）。
- Consumes: 无（独立）。后续 `llm_scorer`（T14）依赖 `LLMClient` 协议。

- [ ] **Step 1: 写失败测试 `tests/unit/scoring/test_llm_client.py`**

```python
import sys
import pytest
from sentiment_thermometer.scoring.llm_client import LLMClient, ZhipuLLMClient, FakeLLMClient


def test_fake_client_returns_payload_and_counts():
    c = FakeLLMClient({"items": [{"index": 0}]})
    assert isinstance(c, LLMClient)
    assert c.complete_json([{"role": "user", "content": "x"}], "hint", max_retries=0) == {"items": [{"index": 0}]}
    assert c.calls == 1


def test_zhipu_complete_json_parses_from_call(monkeypatch):
    c = ZhipuLLMClient(api_key="k", model="glm-4.6", temperature=0.1)
    monkeypatch.setattr(c, "_call", lambda messages, response_format: '{"a": 1}')
    assert c.complete_json([{"role": "user", "content": "x"}], "hint", max_retries=0) == {"a": 1}


def test_zhipu_complete_json_retries_on_bad_json(monkeypatch):
    seq = iter(['not json', '{"a": 1}'])
    c = ZhipuLLMClient(api_key="k")
    monkeypatch.setattr(c, "_call", lambda messages, response_format: next(seq))
    assert c.complete_json([{"role": "user", "content": "x"}], "hint", max_retries=2) == {"a": 1}


def test_zhipu_call_uses_sdk_with_json_format(monkeypatch):
    sink = {}

    class FakeResp:
        def __init__(self, content):
            m = type("M", (), {"content": content})()
            self.choices = [type("C", (), {"message": m})()]

    class FakeZhipuAI:
        def __init__(self, api_key=None, base_url=None):
            class Completions:
                def create(self, **kwargs):
                    sink.update(kwargs)
                    return FakeResp('{"ok": true}')
            self.chat = type("Chat", (), {"completions": Completions()})()

    import types
    mod = types.ModuleType("zhipuai")
    mod.ZhipuAI = FakeZhipuAI
    monkeypatch.setitem(sys.modules, "zhipuai", mod)

    c = ZhipuLLMClient(api_key="k", model="glm-4.6", temperature=0.1)
    obj = c.complete_json([{"role": "user", "content": "x"}], "hint", max_retries=0)
    assert obj == {"ok": True}
    assert sink["model"] == "glm-4.6"
    assert sink["temperature"] == 0.1
    assert sink["response_format"] == {"type": "json_object"}
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/scoring/test_llm_client.py -v`
Expected: FAIL（`ModuleNotFoundError`）。

- [ ] **Step 3: 实现 `sentiment_thermometer/scoring/llm_client.py`**

```python
from __future__ import annotations
import json
from typing import Protocol, runtime_checkable


@runtime_checkable
class LLMClient(Protocol):
    def complete_json(self, messages: list[dict], schema_hint: str, *, max_retries: int) -> dict: ...


class ZhipuLLMClient:
    def __init__(self, api_key: str, model: str = "glm-4.6",
                 temperature: float = 0.1, base_url: str | None = None):
        self._api_key = api_key
        self._model = model
        self._temperature = temperature
        self._base_url = base_url

    def _call(self, messages: list[dict], response_format: dict) -> str:
        from zhipuai import ZhipuAI
        if self._base_url:
            client = ZhipuAI(api_key=self._api_key, base_url=self._base_url)
        else:
            client = ZhipuAI(api_key=self._api_key)
        resp = client.chat.completions.create(
            model=self._model, messages=messages,
            temperature=self._temperature, response_format=response_format,
        )
        return resp.choices[0].message.content

    def complete_json(self, messages: list[dict], schema_hint: str, *, max_retries: int = 2) -> dict:
        fmt = {"type": "json_object"}
        last_err = None
        for _ in range(max_retries + 1):
            raw = self._call(messages, fmt)
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict):
                    return obj
                last_err = ValueError("not a JSON object")
            except (json.JSONDecodeError, ValueError) as e:
                last_err = e
        raise ValueError("LLM did not return valid JSON object after retries: %r" % (last_err,))


class FakeLLMClient:
    def __init__(self, payload: dict):
        self._payload = payload
        self.calls = 0

    def complete_json(self, messages: list[dict], schema_hint: str, *, max_retries: int = 2) -> dict:
        self.calls += 1
        return self._payload
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `python -m pytest tests/unit/scoring/test_llm_client.py -v`
Expected: PASS（4 passed）。

- [ ] **Step 5: 提交**

```bash
git add sentiment_thermometer/scoring/llm_client.py tests/unit/scoring/test_llm_client.py
git commit -m "feat: provider-agnostic LLMClient + Zhipu GLM impl + Fake client (T13)"
```

---

### Task 14: 批处理打分器 `scoring/llm_scorer.py`

**Files:**
- Create: `sentiment_thermometer/scoring/llm_scorer.py`
- Test: `tests/unit/scoring/test_llm_scorer.py`

**Interfaces:**
- Produces: `score(items, entity, client, cfg) -> list[ScoredItem]`（按 `cfg.llm_batch_token_budget` 粗估分批；每批 `build_messages` → `client.complete_json` → `BatchScore` 校验 → 按 `index` 对齐映射为 `ScoredItem`，模型漏掉的 index 跳过）。`_chunk_by_token(items, budget)`（测试可直调）。
- Consumes: `RawItem/ScoredItem/make_scored_item`（T2）、`build_messages/JSON_CONTRACT`（T12）、`BatchScore`（T11）、`LLMClient`（T13）、`Config`（T1）。

- [ ] **Step 1: 写失败测试 `tests/unit/scoring/test_llm_scorer.py`**

```python
from datetime import datetime
from sentiment_thermometer.scoring.llm_scorer import score, _chunk_by_token
from sentiment_thermometer.scoring.llm_client import FakeLLMClient
from sentiment_thermometer.entity import Entity
from sentiment_thermometer.models import make_raw_item, Theme, EventType
from sentiment_thermometer.config import default_config


def _item(t):
    return make_raw_item(title=t, text=t, url="u", source_type="news",
                         source_name="n", timestamp=datetime(2026, 7, 6))


def test_score_maps_payload_to_scored_items_aligned_by_index():
    items = [_item("业绩大增"), _item("被立案调查")]
    payload = {"items": [
        {"index": 0, "sentiment": 0.8, "materiality": 0.7, "event_type": "earnings",
         "theme": "financials", "entities_mentioned": ["X"], "summary": "增", "confidence": 0.9},
        {"index": 1, "sentiment": -0.9, "materiality": 0.95, "event_type": "regulatory",
         "theme": "operations", "entities_mentioned": ["X"], "summary": "立案", "confidence": 0.95},
    ]}
    out = score(items, Entity("stock", "000001.SZ", "CN"), FakeLLMClient(payload), default_config())
    assert len(out) == 2
    assert out[0].sentiment == 0.8 and out[0].event_type == EventType.EARNINGS
    assert out[1].sentiment == -0.9 and out[1].theme == Theme.OPERATIONS


def test_score_skips_items_the_model_dropped():
    items = [_item("a"), _item("b"), _item("c")]
    payload = {"items": [
        {"index": 0, "sentiment": 0.1, "materiality": 0.2, "event_type": "macro",
         "theme": "market", "confidence": 0.5},
        {"index": 2, "sentiment": -0.1, "materiality": 0.2, "event_type": "macro",
         "theme": "market", "confidence": 0.5},
    ]}
    out = score(items, Entity("stock", "000001.SZ", "CN"), FakeLLMClient(payload), default_config())
    assert [s.raw.title for s in out] == ["a", "c"]


def test_score_chunks_by_token_budget():
    items = [_item("x" * 200) for _ in range(5)]   # 每条约 100 token
    payload = {"items": []}
    client = FakeLLMClient(payload)
    cfg = default_config()
    cfg.llm_batch_token_budget = 250  # 强制每批约 2 条 -> 至少 3 批
    score(items, Entity("stock", "000001.SZ", "CN"), client, cfg)
    assert client.calls >= 3


def test_chunk_by_token_single_when_small():
    items = [_item("短")]
    assert _chunk_by_token(items, 6000) == [items]


def test_score_empty_items_no_call():
    client = FakeLLMClient({"items": []})
    assert score([], Entity("stock", "000001.SZ", "CN"), client, default_config()) == []
    assert client.calls == 0
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/scoring/test_llm_scorer.py -v`
Expected: FAIL（`ModuleNotFoundError`）。

- [ ] **Step 3: 实现 `sentiment_thermometer/scoring/llm_scorer.py`**

```python
from __future__ import annotations
from sentiment_thermometer.models import RawItem, ScoredItem, make_scored_item
from sentiment_thermometer.scoring.prompt import build_messages, JSON_CONTRACT
from sentiment_thermometer.scoring.schema import BatchScore


def _chunk_by_token(items: list[RawItem], budget: int) -> list[list[RawItem]]:
    batches: list[list[RawItem]] = []
    cur: list[RawItem] = []
    cur_len = 0
    for it in items:
        ln = len(it.text or "") // 2 + 16   # 中文粗估 ~2 char/token
        if cur and cur_len + ln > budget:
            batches.append(cur)
            cur = []
            cur_len = 0
        cur.append(it)
        cur_len += ln
    if cur:
        batches.append(cur)
    return batches


def _score_batch(batch: list[RawItem], entity, client, cfg) -> list[ScoredItem]:
    messages = build_messages(batch, entity)
    payload = client.complete_json(messages, schema_hint=JSON_CONTRACT, max_retries=cfg.llm_max_retries)
    parsed = BatchScore.model_validate(payload)
    by_index = {it.index: it for it in parsed.items}
    out: list[ScoredItem] = []
    for i, raw in enumerate(batch):
        sc = by_index.get(i)
        if sc is None:
            continue
        out.append(make_scored_item(
            raw=raw, sentiment=sc.sentiment, materiality=sc.materiality,
            event_type=sc.event_type, theme=sc.theme,
            entities_mentioned=sc.entities_mentioned, summary=sc.summary,
            confidence=sc.confidence,
        ))
    return out


def score(items: list[RawItem], entity, client, cfg) -> list[ScoredItem]:
    if not items:
        return []
    out: list[ScoredItem] = []
    for batch in _chunk_by_token(items, cfg.llm_batch_token_budget):
        out.extend(_score_batch(batch, entity, client, cfg))
    return out
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `python -m pytest tests/unit/scoring/test_llm_scorer.py -v`
Expected: PASS（5 passed）。

- [ ] **Step 5: 提交**

```bash
git add sentiment_thermometer/scoring/llm_scorer.py tests/unit/scoring/test_llm_scorer.py
git commit -m "feat: batch LLM scorer with index-aligned mapping (T14)"
```

---

## Phase 3 — 聚合核心（★纯函数★）

### Task 15: 权重 `core/weights.py`

**Files:**
- Create: `sentiment_thermometer/core/__init__.py`（空）, `sentiment_thermometer/core/weights.py`
- Test: `tests/unit/core/__init__.py`（空）, `tests/unit/core/test_weights.py`

**Interfaces:**
- Produces: `source_credibility(source_type, cfg) -> float`、`recency_decay(item_ts, as_of, window, cfg) -> float`、`novelty(item, cfg) -> float`（v1 恒 1.0）、`weight(item: ScoredItem, as_of, window, cfg) -> float = materiality × source_cred × recency × novelty`。
- Consumes: `ScoredItem`（T2）、`TimeWindow.age_fraction`（T3）、`Config`（T1）。

- [ ] **Step 1: 写失败测试 `tests/unit/core/test_weights.py`**

```python
from datetime import datetime
import math
from sentiment_thermometer.core.weights import source_credibility, recency_decay, novelty, weight
from sentiment_thermometer.entity import TimeWindow
from sentiment_thermometer.models import make_raw_item, make_scored_item, EventType, Theme
from sentiment_thermometer.config import default_config


def _scored(sent, mat, source_type, ts):
    raw = make_raw_item(title="t", text="t", url="u", source_type=source_type,
                        source_name="n", timestamp=ts)
    return make_scored_item(raw=raw, sentiment=sent, materiality=mat,
                            event_type=EventType.EARNINGS, theme=Theme.FINANCIALS,
                            entities_mentioned=[], summary="s", confidence=0.9)


def test_source_credibility_mapping_and_default(cfg):
    assert source_credibility("official", cfg) == 1.0
    assert source_credibility("news", cfg) == 0.8
    assert source_credibility("industry", cfg) == 0.6
    assert source_credibility("social", cfg) == 0.4
    assert source_credibility("unknown", cfg) == 0.4


def test_recency_decay_now_is_one_and_decays(cfg):
    as_of = datetime(2026, 7, 7, 12, 0)
    w = TimeWindow(days=7)
    now = datetime(2026, 7, 7, 12, 0)
    assert recency_decay(now, as_of, w, cfg) == 1.0
    half = datetime(2026, 7, 3, 12, 0)   # age_fraction=4/7（≈0.5714）
    assert abs(recency_decay(half, as_of, w, cfg) - math.exp(-1.5 * 4.0 / 7.0)) < 1e-9


def test_weight_combines_factors(cfg):
    as_of = datetime(2026, 7, 7, 12, 0)
    w = TimeWindow(days=7)
    s = _scored(sent=0.5, mat=0.8, source_type="news", ts=as_of)
    # materiality 0.8 * news 0.8 * recency 1.0 * novelty 1.0
    assert abs(weight(s, as_of, w, cfg) - 0.64) < 1e-9


def test_novelty_is_one(cfg):
    assert novelty(None, cfg) == 1.0
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/core/test_weights.py -v`
Expected: FAIL（`ModuleNotFoundError`）。

- [ ] **Step 3: 实现 `sentiment_thermometer/core/weights.py`**

```python
from __future__ import annotations
import math
from sentiment_thermometer.models import ScoredItem


def source_credibility(source_type: str, cfg) -> float:
    return cfg.source_credibility.get(source_type, 0.4)


def recency_decay(item_ts, as_of, window, cfg) -> float:
    age_frac = window.age_fraction(item_ts, as_of)
    return math.exp(-cfg.recency_decay_lambda * age_frac)


def novelty(item, cfg) -> float:
    # 去重幸存者 = 1.0（前置 prep 已剔除转载）；预留接口给事件聚类 novelty
    return 1.0


def weight(item: ScoredItem, as_of, window, cfg) -> float:
    return (
        item.materiality
        * source_credibility(item.raw.source_type, cfg)
        * recency_decay(item.raw.timestamp, as_of, window, cfg)
        * novelty(item, cfg)
    )
```

Create `sentiment_thermometer/core/__init__.py` 与 `tests/unit/core/__init__.py`（各一行 `# package marker`）。

- [ ] **Step 4: 运行测试，确认通过**

Run: `python -m pytest tests/unit/core/test_weights.py -v`
Expected: PASS（4 passed）。

- [ ] **Step 5: 提交**

```bash
git add sentiment_thermometer/core/__init__.py sentiment_thermometer/core/weights.py tests/unit/core/__init__.py tests/unit/core/test_weights.py
git commit -m "feat: weighting (materiality x credibility x recency x novelty) (T15)"
```

---

### Task 16: 校准 `core/calibrate.py`

**Files:**
- Create: `sentiment_thermometer/core/calibrate.py`
- Test: `tests/unit/core/test_calibrate.py`

**Interfaces:**
- Produces: `s_curve(level_raw, k) -> float`（[-1,1]→[0,100]，raw=0→50）；`detect_extreme(level, dispersion, cfg) -> ExtremeFlag | None`；`build_calibration_note(cfg) -> CalibrationNote`。
- Consumes: `ExtremeFlag/CalibrationNote`（T2）、`Config`（T1）。

- [ ] **Step 1: 写失败测试 `tests/unit/core/test_calibrate.py`**

```python
import pytest
from sentiment_thermometer.core.calibrate import s_curve, detect_extreme, build_calibration_note
from sentiment_thermometer.models import ExtremeFlag


def test_s_curve_endpoints_and_center(cfg):
    assert abs(s_curve(0.0, cfg.s_curve_k) - 50.0) < 1e-9
    lo = s_curve(-1.0, cfg.s_curve_k)
    hi = s_curve(1.0, cfg.s_curve_k)
    assert 10.0 < lo < 15.0          # ≈11.9
    assert 85.0 < hi < 90.0          # ≈88.1
    assert s_curve(0.5, cfg.s_curve_k) > 70.0   # raw=0.5 → sigmoid(1)≈73.1（k=2 时略低于线性 75）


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
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/core/test_calibrate.py -v`
Expected: FAIL（`ModuleNotFoundError`）。

- [ ] **Step 3: 实现 `sentiment_thermometer/core/calibrate.py`**

```python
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
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `python -m pytest tests/unit/core/test_calibrate.py -v`
Expected: PASS（6 passed）。

- [ ] **Step 5: 提交**

```bash
git add sentiment_thermometer/core/calibrate.py tests/unit/core/test_calibrate.py
git commit -m "feat: S-curve calibration + extreme/dispersion detection (T16)"
```

### Task 17: 聚合核心（★纯函数★）`core/aggregate.py`

**Files:**
- Create: `sentiment_thermometer/core/aggregate.py`
- Test: `tests/unit/core/test_aggregate.py`

**Interfaces:**
- Produces: `aggregate(scored: list[ScoredItem], *, entity, window, as_of, cfg) -> Temperature`。纯函数：不碰网络/LLM/时钟；权重由 `weight()`（T15）算，校准由 `s_curve/detect_extreme/build_calibration_note`（T16）算。空输入返回中性空读数（level=50, confidence=low, meta.empty=True）。
- Consumes: `ScoredItem/Temperature/ThemeReading/Confidence/ExtremeFlag`（T2）、`TimeWindow`（T3）、`weight`（T15）、`s_curve/detect_extreme/build_calibration_note`（T16）、`Config`（T1）。

**聚合口径（实现须严格遵循）：**
- `level_raw = Σ(sentiment_i × w_i) / Σ(w_i)` ∈ [-1,1]（Σw=0 时取 0）；`level = s_curve(level_raw, k)`。
- `dispersion = Σ w_i (sentiment_i − level_raw)² / Σ w_i`（加权方差，裁剪到 [0,1]）。
- `themes`：按 `theme` 分组，每组子 `level=s_curve(组内加权 sentiment, k)` + 计数 + 代表性 summary（取组内最大权重项）；按计数降序。
- `extreme = detect_extreme(level, dispersion, cfg)`。
- `confidence`：`sample_n`、`source_type_count`（不同 source_type 数）、`source_skew`（最大 source_type 占比）、`window_completeness`（有数据则 1.0）；`completeness` = high（n≥`min_sample_n` 且 source_type_count≥2 且 skew<`source_skew_penalty_threshold`）/ medium（n≥`min_sample_n//2`）/ low（其余），低置信附 `discount_note`。

- [ ] **Step 1: 写失败测试 `tests/unit/core/test_aggregate.py`**

```python
from datetime import datetime
from sentiment_thermometer.core.aggregate import aggregate
from sentiment_thermometer.entity import Entity, TimeWindow
from sentiment_thermometer.models import (
    make_raw_item, make_scored_item, Theme, EventType, Temperature, ExtremeFlag,
)
from sentiment_thermometer.config import default_config


def _s(sent, mat, source_type, theme=Theme.FINANCIALS, etype=EventType.EARNINGS, ts=None):
    ts = ts or datetime(2026, 7, 6)
    raw = make_raw_item(title="t", text="t", url="u", source_type=source_type,
                        source_name=source_type, timestamp=ts)
    return make_scored_item(raw=raw, sentiment=sent, materiality=mat, event_type=etype,
                            theme=theme, entities_mentioned=[], summary="s", confidence=0.9)


def _agg(items, as_of=None):
    return aggregate(items, entity=Entity("stock", "000001.SZ", "CN"),
                     window=TimeWindow(days=7), as_of=as_of or datetime(2026, 7, 7, 12, 0),
                     cfg=default_config())


def test_aggregate_empty_is_neutral_low_confidence():
    t = _agg([])
    assert isinstance(t, Temperature)
    assert t.level == 50.0 and t.dispersion == 0.0
    assert t.themes == [] and t.extreme is None
    assert t.confidence.completeness == "low"
    assert t.meta.get("empty") is True


def test_aggregate_single_item():
    t = _agg([_s(0.8, 0.5, "news")])
    assert 70.0 < t.level < 95.0
    assert t.dispersion == 0.0
    assert len(t.themes) == 1 and t.themes[0].sample_count == 1


def test_aggregate_weighted_bullish_dominates():
    items = [_s(0.8, 0.9, "official"), _s(-0.8, 0.1, "social")]
    t = _agg(items)
    assert t.level > 75.0  # 高权重利好主导


def test_aggregate_materiality_dominates_bearish():
    items = [_s(0.2, 0.1, "social") for _ in range(4)] + [
        _s(-0.9, 0.95, "official", theme=Theme.OPERATIONS, etype=EventType.REGULATORY)]
    t = _agg(items)
    assert t.level < 20.0                                   # 1 条重大利空主导
    assert t.extreme is not None and t.extreme.direction == "pessimism"


def test_aggregate_dispersion_zero_unanimous_positive_when_split():
    unanimous = [_s(0.5, 0.5, "news") for _ in range(3)]
    assert _agg(unanimous).dispersion == 0.0
    split = [_s(1.0, 0.5, "news"), _s(-1.0, 0.5, "news")]
    assert _agg(split).dispersion > 0.0


def test_aggregate_themes_grouped_and_sorted():
    items = [_s(0.5, 0.5, "news", theme=Theme.FINANCIALS),
             _s(0.4, 0.5, "news", theme=Theme.FINANCIALS),
             _s(0.3, 0.5, "news", theme=Theme.MARKET)]
    t = _agg(items)
    assert len(t.themes) == 2
    assert t.themes[0].sample_count == 2 and t.themes[0].theme == Theme.FINANCIALS


def test_aggregate_confidence_high_and_low():
    high = _agg([_s(0.3, 0.5, "news") for _ in range(3)] +
                [_s(0.3, 0.5, "official") for _ in range(3)])
    assert high.confidence.completeness == "high"
    assert high.confidence.discount_note is None
    low = _agg([_s(0.3, 0.5, "news")])
    assert low.confidence.completeness == "low"
    assert low.confidence.discount_note is not None
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/core/test_aggregate.py -v`
Expected: FAIL（`ModuleNotFoundError`）。

- [ ] **Step 3: 实现 `sentiment_thermometer/core/aggregate.py`**

```python
from __future__ import annotations
from datetime import datetime
from collections import defaultdict
from sentiment_thermometer.models import (
    ScoredItem, Temperature, ThemeReading, Confidence,
)
from sentiment_thermometer.core.weights import weight
from sentiment_thermometer.core.calibrate import s_curve, detect_extreme, build_calibration_note


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _themes(scored, ws, total_w, k) -> list[ThemeReading]:
    groups: dict = defaultdict(list)
    for s, w in zip(scored, ws):
        groups[s.theme].append((s, w))
    out: list[ThemeReading] = []
    for theme, members in groups.items():
        tw = sum(w for _, w in members)
        sub_raw = (sum(s.sentiment * w for s, w in members) / tw) if tw > 0 else 0.0
        rep = max(members, key=lambda sw: sw[1])[0]
        out.append(ThemeReading(
            theme=theme, level=s_curve(sub_raw, k),
            sample_count=len(members),
            representative_summary=rep.summary or rep.raw.title,
        ))
    out.sort(key=lambda tr: -tr.sample_count)
    return out


def _confidence(scored, cfg) -> Confidence:
    n = len(scored)
    by_type: dict = defaultdict(int)
    for s in scored:
        by_type[s.raw.source_type] += 1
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


def aggregate(scored: list[ScoredItem], *, entity, window, as_of: datetime, cfg) -> Temperature:
    n = len(scored)
    if n == 0:
        return Temperature(
            entity=entity, window=window, level=50.0, dispersion=0.0, themes=[],
            extreme=None,
            confidence=Confidence(0, 0, 0.0, 0.0, "low", "无可用条目，无读数"),
            calibration=build_calibration_note(cfg), context=None,
            generated_at=as_of, meta={"sample_n": 0, "level_raw": 0.0, "empty": True},
        )

    ws = [weight(s, as_of, window, cfg) for s in scored]
    total_w = sum(ws)
    if total_w > 0:
        level_raw = sum(s.sentiment * w for s, w in zip(scored, ws)) / total_w
        var = sum(w * (s.sentiment - level_raw) ** 2 for s, w in zip(scored, ws)) / total_w
    else:
        level_raw = 0.0
        var = 0.0
    dispersion = _clip01(var)
    level = s_curve(level_raw, cfg.s_curve_k)

    return Temperature(
        entity=entity, window=window, level=level, dispersion=dispersion,
        themes=_themes(scored, ws, total_w, cfg.s_curve_k),
        extreme=detect_extreme(level, dispersion, cfg),
        confidence=_confidence(scored, cfg),
        calibration=build_calibration_note(cfg), context=None,
        generated_at=as_of,
        meta={"sample_n": n, "level_raw": level_raw, "dispersion": dispersion},
    )
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `python -m pytest tests/unit/core/test_aggregate.py -v`
Expected: PASS（7 passed）。

- [ ] **Step 5: 提交**

```bash
git add sentiment_thermometer/core/aggregate.py tests/unit/core/test_aggregate.py
git commit -m "feat: pure-function aggregate -> Temperature (level/dispersion/themes/extreme/conf) (T17)"
```

---

### Task 18: 公开 API `api.py` + 端到端

**Files:**
- Create: `sentiment_thermometer/api.py`
- Modify: `sentiment_thermometer/__init__.py`（填公开 API）
- Test: `tests/test_api.py`

**Interfaces:**
- Produces: `read(entity, window=None, *, cfg=None, llm_client=None, as_of=None, registry=None, cache=None) -> Temperature`（编排 resolve→fetch_all→normalize→dedup→score→aggregate；默认懒构造 ZhipuLLMClient、TTLCache、default_registry；`as_of=None` 时取当前时间——模块内唯一允许的取时点）。
- Consumes: `resolve`（T3）、`fetch_all/default_registry`（T10）、`normalize_items`（T6）、`dedup_items`（T7）、`score`（T14）、`aggregate`（T17）、`ZhipuLLMClient`（T13）、`TTLCache`（T5）、`Config/default_config`（T1）、`TimeWindow`（T3）。

- [ ] **Step 1: 写失败测试 `tests/test_api.py`**

```python
import os
from datetime import datetime
import pytest
from sentiment_thermometer import read, Entity, TimeWindow, Temperature
from sentiment_thermometer.adapters.base import FakeAdapter
from sentiment_thermometer.adapters.retry import TTLCache
from sentiment_thermometer.scoring.llm_client import FakeLLMClient
from sentiment_thermometer.models import make_raw_item
from sentiment_thermometer.config import default_config


def _registry():
    news = make_raw_item(title="业绩平稳增长", text="业绩平稳增长", url="u",
                         source_type="news", source_name="东方财富",
                         timestamp=datetime(2026, 7, 6))
    official = make_raw_item(title="收到立案调查通知", text="公司收到立案调查通知",
                             url="", source_type="official", source_name="巨潮资讯",
                             timestamp=datetime(2026, 7, 6))
    return {
        "cn.eastmoney_news": FakeAdapter([news], key="cn.eastmoney_news", source_type="news"),
        "cn.cninfo": FakeAdapter([official], key="cn.cninfo", source_type="official"),
    }


def _payload():
    return {"items": [
        {"index": 0, "sentiment": 0.2, "materiality": 0.2, "event_type": "earnings",
         "theme": "financials", "confidence": 0.5, "summary": "平稳"},
        {"index": 1, "sentiment": -0.9, "materiality": 0.95, "event_type": "regulatory",
         "theme": "operations", "confidence": 0.95, "summary": "立案"},
    ]}


def test_read_end_to_end_offline():
    t = read(Entity("stock", "000001.SZ", "CN"), TimeWindow(days=7),
             cfg=default_config(), llm_client=FakeLLMClient(_payload()),
             as_of=datetime(2026, 7, 7, 12, 0), registry=_registry(),
             cache=TTLCache(ttl_seconds=60, clock=lambda: 0.0))
    assert isinstance(t, Temperature)
    assert t.confidence.sample_n == 2
    assert t.level < 50.0                                   # 高重要性利空主导
    assert t.extreme is not None and t.extreme.direction == "pessimism"
    assert len(t.themes) == 2


def test_read_dedups_before_scoring():
    dup_news = [make_raw_item(title="同一标题", text="同一标题", url="u", source_type="news",
                              source_name="n", timestamp=datetime(2026, 7, 6))] * 3
    reg = {"cn.eastmoney_news": FakeAdapter(dup_news, key="cn.eastmoney_news"),
           "cn.cninfo": FakeAdapter([], key="cn.cninfo")}
    t = read(Entity("stock", "000001.SZ", "CN"), TimeWindow(days=7),
             cfg=default_config(), llm_client=FakeLLMClient({"items": [
                 {"index": 0, "sentiment": 0.5, "materiality": 0.5, "event_type": "earnings",
                  "theme": "financials", "confidence": 0.8, "summary": "x"}]}),
             as_of=datetime(2026, 7, 7, 12, 0), registry=reg,
             cache=TTLCache(ttl_seconds=60, clock=lambda: 0.0))
    assert t.confidence.sample_n == 1   # 3 条转载去重为 1


@pytest.mark.skipif(not os.environ.get("SENTIMENT_LIVE"),
                    reason="live smoke; set SENTIMENT_LIVE=1 and ZHIPUAI_API_KEY to run")
def test_read_live_smoke():
    t = read(Entity("stock", "000001.SZ", "CN"), TimeWindow(days=7))
    assert isinstance(t, Temperature)
    assert 0.0 <= t.level <= 100.0
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/test_api.py -v`
Expected: FAIL（`ImportError: cannot import name 'read'`）。

- [ ] **Step 3: 实现 `sentiment_thermometer/api.py`**

```python
from __future__ import annotations
import os
from datetime import datetime
from sentiment_thermometer.config import Config, default_config
from sentiment_thermometer.entity import Entity, TimeWindow, resolve
from sentiment_thermometer.adapters.fetch import default_registry, fetch_all
from sentiment_thermometer.adapters.retry import TTLCache
from sentiment_thermometer.prep.normalize import normalize_items
from sentiment_thermometer.prep.dedup import dedup_items
from sentiment_thermometer.scoring.llm_client import LLMClient, ZhipuLLMClient
from sentiment_thermometer.scoring.llm_scorer import score
from sentiment_thermometer.core.aggregate import aggregate
from sentiment_thermometer.models import Temperature


def _default_llm_client(cfg: Config) -> LLMClient:
    key = os.environ.get(cfg.llm_api_key_env, "")
    return ZhipuLLMClient(api_key=key, model=cfg.llm_model, temperature=cfg.llm_temperature)


def read(entity: Entity, window: TimeWindow | None = None, *,
         cfg: Config | None = None, llm_client: LLMClient | None = None,
         as_of: datetime | None = None, registry=None, cache=None) -> Temperature:
    cfg = cfg or default_config()
    if as_of is None:
        as_of = datetime.now()            # 模块内唯一允许的取时点
    window = window or TimeWindow(days=cfg.window_default_days)
    registry = registry if registry is not None else default_registry()
    cache = cache or TTLCache(ttl_seconds=cfg.cache_ttl_seconds)
    if llm_client is None:
        llm_client = _default_llm_client(cfg)

    queries = resolve(entity, window, as_of, cfg)
    raws = fetch_all(entity, queries, window, as_of,
                     registry=registry, cache=cache, cfg=cfg)
    raws = normalize_items(raws)
    raws = dedup_items(raws, jaccard_threshold=cfg.dedup_jaccard_threshold, k=cfg.dedup_shingle_k)
    scored = score(raws, entity, llm_client, cfg)
    return aggregate(scored, entity=entity, window=window, as_of=as_of, cfg=cfg)
```

- [ ] **Step 4: 填充公开 API `sentiment_thermometer/__init__.py`**

```python
from sentiment_thermometer.api import read
from sentiment_thermometer.entity import Entity, TimeWindow
from sentiment_thermometer.models import Temperature, RawItem, ScoredItem

__all__ = ["read", "Entity", "TimeWindow", "Temperature", "RawItem", "ScoredItem"]
```

- [ ] **Step 5: 运行测试，确认通过**

Run: `python -m pytest tests/test_api.py -v`
Expected: PASS（2 passed, 1 skipped）。

- [ ] **Step 6: 全量回归 + 提交**

Run: `python -m pytest -q`
Expected: 全绿（约 66 passed, 1 skipped）。
```bash
git add sentiment_thermometer/api.py sentiment_thermometer/__init__.py tests/test_api.py
git commit -m "feat: public read() API wiring pipeline end-to-end (T18)"
```

---

## 自检（作者自查，已逐项核对）

**1. Spec 覆盖（Phase 0–3 范围）：**
- §3.1 `Temperature` 结构（level/dispersion/themes/extreme/confidence/calibration/context）→ T2 定义、T17 填充（context 留 None，phase 5）。✅
- §3.2 启发式校准（S 曲线 + 静态 p10/p90）→ T16。✅
- §3.3 置信度规则（N/信源种类/偏斜/窗口）→ T17 `_confidence`。✅
- §4 架构（实体无关链路 + 可插拔适配器）→ T3 resolve / T4 协议 / T8·T9 适配器 / T18 编排。✅
- §5.1 实体解析（stock 完整；sector/market 显式 NotImplementedError）→ T3。✅
- §5.2 `SourceAdapter` 协议 + `RawItem` → T4 / T2。✅
- §5.3 A 股三源（新闻/社交/公告）→ T8（新闻+社交同源分类）+ T9（公告）；「三源」= 三类 source_type 满足。✅
- §5.5 重试+缓存兜底+标题去重 → T5 / T7。✅
- §6 LLM 逐条结构化打分 + 防偏 prompt + 批处理 → T11/T12/T13/T14。✅
- §8 聚合核心（权重公式 / level / dispersion / themes / extreme / confidence）→ T15/T16/T17。✅
- §9.1 公开 API `read()` → T18。✅
- §14 DoD：spot_check/回测属 phase 6（范围外，本 plan 不实现，已声明）；aggregate 单测、三源抓取+重试缓存+去重、`read()` 产出 Temperature → 均覆盖。✅

**2. 占位符扫描：** 无 TBD/TODO/「类似 Task N」/「补充错误处理」；每个代码步骤均含完整可运行代码；范围外项用显式 `NotImplementedError` 而非 TODO。✅

**3. 类型/签名一致性（跨任务抽检）：** `make_raw_item`/`make_scored_item`(T2) → 在 T4–T10、T14、T15、T18 一致；`weight(item, as_of, window, cfg)`(T15) → T17 一致；`s_curve/detect_extreme/build_calibration_note`(T16) → T17 一致；`score(items, entity, client, cfg)`(T14) → T18 一致；`aggregate(scored, *, entity, window, as_of, cfg)`(T17) → T18 一致；`fetch_all(entity, queries, window, as_of, *, registry, cache, cfg, sleep)`(T10) → T18 一致；`default_registry()`(T10) → T18 一致。✅

**4. 已知边界（诚实声明）：**
- v1 校准为启发式，`calibration` 字段如实记录（T16）。
- akshare 列名易变：T8/T9 用多候选映射 + T8 Step7 联网核对步骤兜底；适配器全注入 fetcher 可离线测。
- `social.py` 按 akshare 现实合并进 `eastmoney_news.py`（File Structure 已说明 deviation）。
- 回测/评估、Context、报告、US·KR 适配器为本 plan 范围外，留后续 plan。

