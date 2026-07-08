# 情绪温度计 · Phase 4 — 事件聚类（抗稀释 v2）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 LLM 打分之后、聚合之前，把「同一事件被多家不同角度报道」的多条 `ScoredItem` 聚成 1 个 `EventCluster`，喂给 phase 3 的纯函数 `aggregate()`，使重大事件不再被简单平均稀释。

**Architecture:** 新增 `cluster/event_cluster.py` 纯函数 `cluster_events(scored, cfg) -> list[ScoredItem | EventCluster]`：按 `event_type` 分桶，桶内对「标题+摘要」做 shingling+Jaccard 的**连通分量**（union-find，确定性、与顺序无关），成员数 ≥ `cluster_min_size` 出 `EventCluster`，否则原样吐 `ScoredItem` 单例。复用 `prep/dedup.shingles/jaccard`（DRY）。为了让 `aggregate()`/`weights.weight()` 同时吃 `ScoredItem | EventCluster`，新增 `core/_view.py` 的 `AggView` + `to_view(item)` 统一扁平视图——这是唯一打破 `weights ↔ aggregate` 循环 import 的缝；两个核心函数**签名对外不变**，内部改为读 view，既有数值断言全绿。

**Tech Stack:** Python 3.11 · 无新依赖（复用 stdlib + 已有 prep/dedup 原语）· pytest（已有）。

## Global Constraints

> 本 plan 在 phase 0–3 已合并的代码上增量开发。phase 0–3 的全局约束继续生效（无全局时钟、离线可测、LLM 走 `LLMClient` 协议、CN stock only、`sector`/`market` 仍 `NotImplementedError`）。以下为 phase 4 专属约束。

- **范围（仅 phase 4）**：事件聚类 + 让聚合核心吃 `ScoredItem | EventCluster`。Context(K线/资金流/PE) / CLI·HTML 报告 / 评估套件 / US·KR 适配器 / 本地模型 均为**后续 plan**，本 plan 不实现。
- **现实 vs spec 的偏差（已核对源码，必须照此实现）**：spec §7/§8 与早期 brainstorming 假设 `aggregate()` 已吃 `list[ScoredItem | EventCluster]`；但真实代码 `aggregate(scored: list[ScoredItem])` **只认 ScoredItem**，且内部伸手到 `.raw.source_type/.timestamp/.title` 二级字段。故本 plan 含对 `aggregate.py`/`weights.py` 的**行为保持型泛化重构**（经 `core/_view.py`）。既有 `test_aggregate.py`/`test_weights.py` 断言的是**数值/行为**而非内部访问路径，重构后必须继续全绿——这是每个相关 Task 的验收条件。
- **聚类相似度 = 词形（lexical），不上 embeddings**：v1 用 `shingles` + `jaccard`（复用 `prep/dedup`），保持离线可测、不增依赖。同义改写（不同措辞的同事件）在 v1 **可能不聚类**——这是已知限，记录在 cluster 模块 docstring 与 spec §13 风险节；embeddings 留 phase 8。
- **dedup 与 cluster 的分层（必须遵守）**：`prep/dedup.dedup_items`（仅标题、阈值 `dedup_jaccard_threshold=0.8`、打分**前**）删近似转载、省 LLM 调用；`cluster_events`（标题+摘要、阈值 `cluster_jaccard_threshold=0.5`、打分**后**）合并同事件多角度报道。Jaccard∈[0.5, 0.8) 的条目会「过 dedup、进 cluster」，正合意图。两者都用 `prep/dedup.shingles/jaccard`。
- **聚类键 = `(event_type, 标题+摘要相似度)`**：「主实体」维度在一次 `read()`（单实体）内恒定，故不进分桶键（所有 `ScoredItem` 都属于被查实体）。多实体批量不在范围。
- **无全局时钟**：聚类是纯函数、不读时间；`EventCluster.first_seen/last_seen` 取自成员 `raw.timestamp`，不调 `datetime.now()`。
- **确定性**：聚类用 union-find（与输入顺序无关）+ 输出按原始下标稳定排序；同输入必同输出（可单测）。
- **离线可测**：`cluster_events`/`make_event_cluster`/`to_view` 全是纯函数；单测直接构造 `ScoredItem`/`EventCluster`，零网络零 LLM。
- **`commit` 粒度**：每 Task 末尾一次提交，信息形如 `feat(cluster): ... (P4-Tn)`。仓库已是 git（phase 0–3 在 `main`，20 commits）；**先开新分支** `phase4-event-cluster` 再开发（见 Task 1 Step 0）。

## File Structure（本 plan 范围内创建/修改的文件）

```
D:/claude/invest_tool/
├── sentiment_thermometer/
│   ├── models.py                     # P4-T1 修改：新增 EventCluster + make_event_cluster + _mode
│   ├── config.py                     # P4-T2 修改：新增 cluster_* 4 个旋钮
│   ├── core/
│   │   ├── _view.py                  # P4-T3 新增：AggView + to_view(item)（打破循环 import 的缝）
│   │   ├── weights.py                # P4-T4 修改：weight() 经 to_view 吃 ScoredItem|EventCluster（签名不变）
│   │   └── aggregate.py              # P4-T5 修改：aggregate() 经 to_view 吃 ScoredItem|EventCluster（签名不变）
│   ├── cluster/
│   │   ├── __init__.py               # P4-T6 新增（空，package marker）
│   │   └── event_cluster.py          # P4-T6 新增：cluster_events() + _DSU + _cluster_text
│   ├── api.py                        # P4-T7 修改：score→aggregate 之间按 cfg.cluster_enabled 接入 cluster_events
│   └── __init__.py                   # P4-T7 修改：导出 EventCluster
└── tests/
    ├── unit/
    │   ├── test_models.py            # P4-T1 扩展：make_event_cluster 行为
    │   ├── test_config.py            # P4-T2 扩展：cluster_* 默认值
    │   ├── core/
    │   │   ├── test_view.py          # P4-T3 新增：to_view 两种类型
    │   │   ├── test_weights.py       # P4-T4 扩展：weight(EventCluster)
    │   │   └── test_aggregate.py     # P4-T5 扩展：aggregate(EventCluster) 抗稀释
    │   └── cluster/
    │       ├── __init__.py           # P4-T6 新增（空）
    │       └── test_event_cluster.py # P4-T6 新增：聚类行为
    └── test_api.py                   # P4-T7 扩展：端到端抗稀释 + 开关
```

**与 spec §4.1 的说明**：spec 模块布局里有 `cluster/event_cluster（路线 A：事件聚类去重）`，本 plan 落地它。`core/_view.py` 是 spec 未列的**实现缝**（为打破循环 import、让两个核心函数统一吃 union 类型而加），属合理的实现细化（与 phase 0–3 合并 `social.py`、新增 `_columns.py` 同性质的偏差）。

---

## Task 1: `EventCluster` 模型 + `make_event_cluster` 工厂（`models.py`）

**Files:**
- Modify: `sentiment_thermometer/models.py`（在文件末尾追加 `EventCluster` dataclass、`_mode`、`make_event_cluster`）
- Test: `tests/unit/test_models.py`（追加 `test_make_event_cluster_aggregates_members`、`test_event_cluster_is_frozen`）

**Interfaces:**
- Produces: `EventCluster`（frozen dataclass，字段见下）；`make_event_cluster(members: list[ScoredItem]) -> EventCluster`（纯函数，从成员聚合所有字段）。
- Consumes: `ScoredItem`（既有）、`EventType/Theme`（既有）。
- 被后续 Task 依赖：`core/_view.py`（P4-T3）、`cluster/event_cluster.py`（P4-T6）按字段名读取。

`EventCluster` 字段（spec §7 + 必要扩展）：
```python
event_type: EventType              # 成员共享（聚类键）
sentiment: float                   # [-1,1] 成员 materiality 加权均值（wsum>0 否则简单均值）
materiality: float                 # [0,1] 成员 max（重大事件主导）
theme: Theme                       # 成员 modal（同票取最早出现）
item_count: int                    # 成员数
source_span: int                   # 成员覆盖的 distinct source_type 数（多样性，记录供 phase 5/8）
first_seen: datetime               # 成员 raw.timestamp 的 min（spec §7）
last_seen: datetime                # 成员 raw.timestamp 的 max（扩展；喂 recency，见 P4-T3）
summary: str                       # 最高 (materiality, confidence) 成员的 summary 或其 raw.title
source_type: str                   # 成员 raw.source_type 的 modal（喂 confidence/view）
title: str                         # 最高 (materiality, confidence) 成员的 raw.title（喂 themes 兜底）
members: tuple[ScoredItem, ...]    # 留证（frozen tuple，供 phase 5 报告/调试）
```

- [ ] **Step 0: 开发分支**

Run:
```bash
cd /d/claude/invest_tool
git checkout -b phase4-event-cluster
git status   # 确认在 main 的干净基础上
```

- [ ] **Step 1: 写失败测试（追加到 `tests/unit/test_models.py` 末尾）**

在 `tests/unit/test_models.py` 顶部 import 行追加 `EventCluster, make_event_cluster`：
```python
from sentiment_thermometer.models import (
    RawItem, ScoredItem, Temperature, ExtremeFlag, Confidence, CalibrationNote,
    ThemeReading, Context, EventType, Theme, make_raw_item, make_scored_item,
    EventCluster, make_event_cluster,
)
```
在文件末尾追加：
```python
def _member(title, source_type, sentiment, materiality, theme, ts, summary=None, confidence=0.9):
    raw = make_raw_item(title=title, text=title, url="u", source_type=source_type,
                        source_name=source_type, timestamp=ts)
    return make_scored_item(raw=raw, sentiment=sentiment, materiality=materiality,
                            event_type=EventType.EARNINGS, theme=theme,
                            entities_mentioned=[], summary=summary or title, confidence=confidence)


def test_make_event_cluster_aggregates_members():
    ts1 = datetime(2026, 7, 5); ts2 = datetime(2026, 7, 6)
    m1 = _member("平安银行业绩大增", "news",      sentiment=0.8, materiality=0.7,
                 theme=Theme.FINANCIALS, ts=ts1, summary="业绩大增", confidence=0.9)
    m2 = _member("平安银行净利增长", "official",  sentiment=0.6, materiality=0.9,
                 theme=Theme.FINANCIALS, ts=ts2, summary="净利增长", confidence=0.95)
    c = make_event_cluster([m1, m2])
    assert isinstance(c, EventCluster)
    assert c.event_type == EventType.EARNINGS
    assert c.materiality == 0.9                       # max
    assert c.item_count == 2
    assert c.source_span == 2                         # news + official
    assert c.first_seen == ts1 and c.last_seen == ts2
    # materiality 加权均值：(0.8*0.7 + 0.6*0.9)/(0.7+0.9) = 1.10/1.6 = 0.6875
    assert abs(c.sentiment - 0.6875) < 1e-9
    assert c.theme == Theme.FINANCIALS                # modal
    assert c.source_type == "news"                    # 两类各 1 票 → 取最早出现(m1=news)
    # 代表 = 最高 (materiality, confidence) = m2
    assert c.summary == "净利增长" and c.title == "平安银行净利增长"
    assert c.members == (m1, m2)


def test_event_cluster_is_frozen():
    c = make_event_cluster([_member("t", "news", 0.1, 0.2, Theme.MARKET, datetime(2026, 7, 6))])
    with pytest.raises(Exception):
        c.materiality = 0.99   # frozen 不可变
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/test_models.py -v`
Expected: FAIL（`ImportError: cannot import name 'EventCluster'`）。

- [ ] **Step 3: 实现（追加到 `sentiment_thermometer/models.py` 末尾）**

```python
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
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `python -m pytest tests/unit/test_models.py -v`
Expected: PASS（既有 3 + 新增 2 = 5 passed）。

- [ ] **Step 5: 全量回归 + 提交**

Run: `python -m pytest -q`
Expected: PASS（phase 0–3 的 67 个零回归 + 本 Task 新增 2 = 69 passed + 1 skipped）。
```bash
git add sentiment_thermometer/models.py tests/unit/test_models.py
git commit -m "feat(cluster): EventCluster model + make_event_cluster factory (P4-T1)"
```

---

## Task 2: Config 聚类旋钮（`config.py`）

**Files:**
- Modify: `sentiment_thermometer/config.py`（在 `dedup_shingle_k` 之后、`retry_backoff_seconds` 之前插入 4 个字段）
- Test: `tests/unit/test_config.py`（追加断言）

**Interfaces:**
- Produces: `Config.cluster_enabled: bool = True`、`cluster_jaccard_threshold: float = 0.5`、`cluster_shingle_k: int = 4`、`cluster_min_size: int = 2`。
- 被后续 Task 依赖：`cluster_events`（P4-T6）读这 4 个；`api.read`（P4-T7）读 `cluster_enabled`。

- [ ] **Step 1: 写失败测试（追加到 `tests/unit/test_config.py` 的 `test_default_config_has_documented_defaults` 函数末尾，`assert c.llm_temperature == 0.1` 之前）**

在 `test_default_config_has_documented_defaults` 内、`assert c.llm_temperature == 0.1` 这一行**之前**插入：
```python
    assert c.cluster_enabled is True
    assert c.cluster_jaccard_threshold == 0.5
    assert c.cluster_shingle_k == 4
    assert c.cluster_min_size == 2
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/test_config.py -v`
Expected: FAIL（`AttributeError: 'Config' object has no attribute 'cluster_enabled'`）。

- [ ] **Step 3: 实现（修改 `sentiment_thermometer/config.py`）**

在 `dedup_shingle_k: int = 4` 这一行之后、`# 重试/缓存` 注释之前插入：
```python
    # 事件聚类（phase 4）
    cluster_enabled: bool = True
    cluster_jaccard_threshold: float = 0.5    # 低于 dedup 0.8：合并同事件多角度，非近似转载
    cluster_shingle_k: int = 4
    cluster_min_size: int = 2                 # 成员数 < 此值的同事件组原样吐 ScoredItem 单例
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `python -m pytest tests/unit/test_config.py -v`
Expected: PASS（2 passed）。

- [ ] **Step 5: 提交**

```bash
git add sentiment_thermometer/config.py tests/unit/test_config.py
git commit -m "feat(cluster): Config knobs cluster_enabled/threshold/k/min_size (P4-T2)"
```

---

## Task 3: 统一视图 `core/_view.py`（`AggView` + `to_view`）

**Files:**
- Create: `sentiment_thermometer/core/_view.py`
- Test: `tests/unit/core/test_view.py`

**Interfaces:**
- Produces: `AggView`（frozen dataclass：`sentiment, materiality, theme, source_type, timestamp, summary, title`，全扁平）；`to_view(item: ScoredItem | EventCluster) -> AggView`。
- Consumes: `ScoredItem`、`EventCluster`（P4-T1）、`Theme`（既有）。**只 import `models`**——这是它能在 `weights` 与 `aggregate` 之间共享而不产生循环 import 的关键。
- 被后续 Task 依赖：`weights.weight`（P4-T4）、`aggregate`（P4-T5）经 `to_view` 统一读取。

- [ ] **Step 1: 写失败测试 `tests/unit/core/test_view.py`**

```python
from datetime import datetime
from sentiment_thermometer.core._view import to_view, AggView
from sentiment_thermometer.models import (
    make_raw_item, make_scored_item, make_event_cluster, EventType, Theme,
)


def _scored(title="t", source_type="news", sentiment=0.4, materiality=0.5,
            theme=Theme.FINANCIALS, ts=None, summary="s"):
    ts = ts or datetime(2026, 7, 6)
    raw = make_raw_item(title=title, text=title, url="u", source_type=source_type,
                        source_name=source_type, timestamp=ts)
    return make_scored_item(raw=raw, sentiment=sentiment, materiality=materiality,
                            event_type=EventType.EARNINGS, theme=theme,
                            entities_mentioned=[], summary=summary, confidence=0.9)


def test_to_view_scored_item_flattens_raw_fields():
    s = _scored(title="标题", source_type="official", sentiment=0.7, materiality=0.8,
                theme=Theme.OPERATIONS, ts=datetime(2026, 7, 5, 9, 0), summary="摘要")
    v = to_view(s)
    assert isinstance(v, AggView)
    assert v.sentiment == 0.7 and v.materiality == 0.8
    assert v.theme == Theme.OPERATIONS and v.source_type == "official"
    assert v.timestamp == datetime(2026, 7, 5, 9, 0)
    assert v.summary == "摘要" and v.title == "标题"


def test_to_view_event_cluster_uses_cluster_fields_and_last_seen():
    m1 = _scored(title="平安银行业绩大增", source_type="news", sentiment=0.8,
                 materiality=0.7, ts=datetime(2026, 7, 5), summary="业绩大增")
    m2 = _scored(title="平安银行净利增长", source_type="official", sentiment=0.6,
                 materiality=0.9, ts=datetime(2026, 7, 6), summary="净利增长")
    c = make_event_cluster([m1, m2])
    v = to_view(c)
    assert v.sentiment == c.sentiment and v.materiality == c.materiality     # 0.9 max
    assert v.theme == c.theme and v.source_type == c.source_type
    assert v.timestamp == c.last_seen            # recency 用最新报道时间（事件仍新鲜）
    assert v.summary == c.summary and v.title == c.title
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/core/test_view.py -v`
Expected: FAIL（`ModuleNotFoundError: No module named 'sentiment_thermometer.core._view'`）。

- [ ] **Step 3: 实现 `sentiment_thermometer/core/_view.py`**

```python
from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime
from sentiment_thermometer.models import ScoredItem, EventCluster, Theme


@dataclass(frozen=True)
class AggView:
    """aggregate/weights 对「打分条目」的统一扁平视图。

    ScoredItem 与 EventCluster 形状不同（前者嵌套 .raw.*，后者扁平），
    to_view 把两者归一到这里，使聚合核心不必关心输入是单条还是聚类。
    """
    sentiment: float
    materiality: float
    theme: Theme
    source_type: str
    timestamp: datetime
    summary: str
    title: str


def to_view(item) -> AggView:
    if isinstance(item, EventCluster):
        # 聚类：recency 用 last_seen（最新报道 = 事件仍新鲜），避免长跨度事件被过度衰减
        return AggView(
            sentiment=item.sentiment, materiality=item.materiality, theme=item.theme,
            source_type=item.source_type, timestamp=item.last_seen,
            summary=item.summary, title=item.title,
        )
    # ScoredItem
    return AggView(
        sentiment=item.sentiment, materiality=item.materiality, theme=item.theme,
        source_type=item.raw.source_type, timestamp=item.raw.timestamp,
        summary=item.summary, title=item.raw.title,
    )
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `python -m pytest tests/unit/core/test_view.py -v`
Expected: PASS（2 passed）。

- [ ] **Step 5: 提交**

```bash
git add sentiment_thermometer/core/_view.py tests/unit/core/test_view.py
git commit -m "feat(cluster): AggView + to_view union adapter (P4-T3)"
```

---

## Task 4: 泛化 `weights.weight` 吃 `ScoredItem | EventCluster`

**Files:**
- Modify: `sentiment_thermometer/core/weights.py`（`weight()` 内部先 `to_view`）
- Test: `tests/unit/core/test_weights.py`（追加 `test_weight_accepts_event_cluster`；既有 4 个保持不变）

**Interfaces:**
- Produces: `weight(item: ScoredItem | EventCluster, as_of, window, cfg) -> float`（**签名不变**，仍接受原 `item`；内部经 `to_view` 读扁平字段）。
- Consumes: `to_view`（P4-T3）。
- 行为保持：对 `ScoredItem` 输入，`weight()` 数值与重构前**完全一致**（既有 `test_weight_combines_factors` 断言 0.64 必须继续通过）。

- [ ] **Step 1: 写失败测试（追加到 `tests/unit/core/test_weights.py` 末尾）**

在 `tests/unit/core/test_weights.py` 顶部 import 区追加：
```python
from sentiment_thermometer.models import make_event_cluster
```
文件末尾追加：
```python
def test_weight_accepts_event_cluster(cfg):
    from sentiment_thermometer.core.weights import weight
    as_of = datetime(2026, 7, 7, 12, 0)
    w = TimeWindow(days=7)
    # 两个 official 成员，时间=as_of（recency=1.0）；materiality max=0.9；modal source=official(cred 1.0)
    m1 = _scored(sent=0.5, mat=0.9, source_type="official", ts=as_of)
    m2 = _scored(sent=0.4, mat=0.5, source_type="official", ts=as_of)
    c = make_event_cluster([m1, m2])
    # weight = materiality(0.9) * source_cred(official=1.0) * recency(1.0) * novelty(1.0) = 0.9
    assert abs(weight(c, as_of, w, cfg) - 0.9) < 1e-9
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/core/test_weights.py -v`
Expected: FAIL（新测试因 `weight(c)` 当前读 `c.raw.source_type` 抛 `AttributeError`；既有 4 个仍 PASS）。

- [ ] **Step 3: 实现（修改 `sentiment_thermometer/core/weights.py`）**

把整个文件替换为：
```python
from __future__ import annotations
import math
from sentiment_thermometer.models import ScoredItem, EventCluster
from sentiment_thermometer.core._view import to_view


def source_credibility(source_type: str, cfg) -> float:
    return cfg.source_credibility.get(source_type, 0.4)


def recency_decay(item_ts, as_of, window, cfg) -> float:
    age_frac = window.age_fraction(item_ts, as_of)
    return math.exp(-cfg.recency_decay_lambda * age_frac)


def novelty(item, cfg) -> float:
    # 去重幸存者 = 1.0；事件聚类抗稀释来自 collapse + materiality=max 主导，novelty 保持 1.0
    return 1.0


def weight(item: ScoredItem | EventCluster, as_of, window, cfg) -> float:
    v = to_view(item)
    return (
        v.materiality
        * source_credibility(v.source_type, cfg)
        * recency_decay(v.timestamp, as_of, window, cfg)
        * novelty(item, cfg)
    )
```

- [ ] **Step 4: 运行测试，确认通过（含既有 4 个数值断言）**

Run: `python -m pytest tests/unit/core/test_weights.py -v`
Expected: PASS（5 passed，含 `test_weight_combines_factors` 的 0.64）。

- [ ] **Step 5: 提交**

```bash
git add sentiment_thermometer/core/weights.py tests/unit/core/test_weights.py
git commit -m "feat(cluster): weight() consumes ScoredItem|EventCluster via to_view (P4-T4)"
```

---

## Task 5: 泛化 `aggregate` 吃 `ScoredItem | EventCluster`

**Files:**
- Modify: `sentiment_thermometer/core/aggregate.py`（内部全用 `AggView`；签名放宽类型注解）
- Test: `tests/unit/core/test_aggregate.py`（追加 2 个聚类测试；既有 7 个保持不变）

**Interfaces:**
- Produces: `aggregate(items: list[ScoredItem | EventCluster], *, entity, window, as_of, cfg) -> Temperature`（**对外行为/签名不变**，仅类型注解从 `list[ScoredItem]` 放宽为 union；内部 `_themes/_confidence` 改读 `AggView`）。
- Consumes: `to_view`（P4-T3）、`weight`（P4-T4）、`s_curve/detect_extreme/build_calibration_note`（既有）。
- 行为保持：对 `list[ScoredItem]` 输入，`level/dispersion/themes/confidence` 与重构前**完全一致**——既有 7 个 `test_aggregate_*` 必须继续全绿。

- [ ] **Step 1: 写失败测试（追加到 `tests/unit/core/test_aggregate.py` 末尾）**

在 `tests/unit/core/test_aggregate.py` 顶部 import 区把 `make_scored_item, Theme, EventType, Temperature, ExtremeFlag,` 那行之后，追加导入 `make_event_cluster, EventCluster`：
```python
from sentiment_thermometer.models import (
    make_raw_item, make_scored_item, make_event_cluster, EventCluster,
    Theme, EventType, Temperature, ExtremeFlag,
)
```
文件末尾追加：
```python
def test_aggregate_accepts_event_cluster():
    # 1 个聚类（10 条「业绩平稳」塌缩：mat0.3 / sentiment+0.3 / modal news）+ 1 条重大利空单例
    flat_members = [_s(0.3, 0.3, "news", theme=Theme.FINANCIALS, etype=EventType.EARNINGS)
                    for _ in range(10)]
    cluster = make_event_cluster(flat_members)
    major = _s(-0.9, 0.95, "official", theme=Theme.OPERATIONS, etype=EventType.REGULATORY)
    t = _agg([cluster, major])
    assert isinstance(t, Temperature)
    assert t.confidence.sample_n == 2          # 1 cluster + 1 singleton
    assert t.level < 25.0                       # 重大利空主导（抗稀释）


def test_aggregate_cluster_dominates_more_than_diluted_singletons():
    # 同样 10 条 +0.3 不聚类（直接喂），会被稀释到接近中性
    diluted = [_s(0.3, 0.3, "news", theme=Theme.FINANCIALS, etype=EventType.EARNINGS)
               for _ in range(10)]
    diluted.append(_s(-0.9, 0.95, "official", theme=Theme.OPERATIONS, etype=EventType.REGULATORY))
    flat_members = [_s(0.3, 0.3, "news", theme=Theme.FINANCIALS, etype=EventType.EARNINGS)
                    for _ in range(10)]
    clustered = _agg([make_event_cluster(flat_members),
                      _s(-0.9, 0.95, "official", theme=Theme.OPERATIONS, etype=EventType.REGULATORY)])
    assert clustered.level < _agg(diluted).level   # 聚类后利空更主导
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/core/test_aggregate.py -v`
Expected: FAIL（2 个新测试因 `aggregate` 当前对 `EventCluster` 读 `.raw` 抛 `AttributeError`；既有 7 个仍 PASS）。

- [ ] **Step 3: 实现（把 `sentiment_thermometer/core/aggregate.py` 整文件替换）**

```python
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
```

- [ ] **Step 4: 运行测试，确认通过（含既有 7 个）**

Run: `python -m pytest tests/unit/core/test_aggregate.py -v`
Expected: PASS（9 passed）。

- [ ] **Step 5: 全量回归 + 提交**

Run: `python -m pytest -q`
Expected: PASS（phase 0–3 + P4-T1~T4 全绿）。
```bash
git add sentiment_thermometer/core/aggregate.py tests/unit/core/test_aggregate.py
git commit -m "feat(cluster): aggregate() consumes ScoredItem|EventCluster via views (P4-T5)"
```

---

## Task 6: 聚类器 `cluster/event_cluster.py`

**Files:**
- Create: `sentiment_thermometer/cluster/__init__.py`（package marker）、`sentiment_thermometer/cluster/event_cluster.py`
- Test: `tests/unit/cluster/__init__.py`（package marker）、`tests/unit/cluster/test_event_cluster.py`

**Interfaces:**
- Produces: `cluster_events(scored: list[ScoredItem], cfg) -> list[ScoredItem | EventCluster]`（纯函数，确定性）；内部 `_DSU`（并查集）、`_cluster_text(s)`（标题+摘要）。
- Consumes: `ScoredItem`、`EventCluster/make_event_cluster`（P4-T1）、`prep/dedup.shingles/jaccard`（既有，DRY）、`Config.cluster_*`（P4-T2）。
- 聚类规则：按 `event_type` 分桶 → 桶内对 `shingles(_cluster_text(s), k)` 两两 `jaccard ≥ cluster_jaccard_threshold` 建边 → union-find 连通分量 → 成员数 ≥ `cluster_min_size` 出 `EventCluster`，否则每成员原样吐 `ScoredItem` → 输出按原始下标稳定排序。

- [ ] **Step 1: 写失败测试 `tests/unit/cluster/test_event_cluster.py`**

```python
from datetime import datetime
from sentiment_thermometer.cluster.event_cluster import cluster_events
from sentiment_thermometer.models import (
    make_raw_item, make_scored_item, make_event_cluster, ScoredItem, EventCluster,
    EventType, Theme,
)
from sentiment_thermometer.config import default_config


def _s(title, etype=EventType.EARNINGS, source_type="news", sentiment=0.3,
        materiality=0.3, theme=Theme.FINANCIALS, ts=None, summary=None):
    ts = ts or datetime(2026, 7, 6)
    raw = make_raw_item(title=title, text=title, url="u", source_type=source_type,
                        source_name=source_type, timestamp=ts)
    return make_scored_item(raw=raw, sentiment=sentiment, materiality=materiality,
                            event_type=etype, theme=theme, entities_mentioned=[],
                            summary=summary if summary is not None else title, confidence=0.9)


def test_clusters_same_event_same_type():
    items = [
        _s("平安银行业绩大增", summary="平安银行上半年净利润同比增长"),
        _s("平安银行净利增长", summary="平安银行上半年净利润同比增长"),  # 摘要相同 → 高 jaccard
    ]
    out = cluster_events(items, default_config())
    assert len(out) == 1
    assert isinstance(out[0], EventCluster) and out[0].item_count == 2


def test_does_not_cluster_different_event_type():
    # 标题+摘要完全相同，但 event_type 不同 → 分桶不同 → 不聚类
    items = [
        _s("平安银行业绩大增", etype=EventType.EARNINGS, summary="同一文本"),
        _s("平安银行业绩大增", etype=EventType.REGULATORY, summary="同一文本"),
    ]
    out = cluster_events(items, default_config())
    assert len(out) == 2 and all(isinstance(x, ScoredItem) for x in out)


def test_does_not_cluster_unrelated_events():
    items = [
        _s("平安银行业绩大增", summary="平安银行上半年净利润同比增长"),
        _s("某光伏公司中标大单", summary="某光伏公司中标海外大额订单"),  # 完全不同
    ]
    out = cluster_events(items, default_config())
    assert len(out) == 2 and all(isinstance(x, ScoredItem) for x in out)


def test_min_size_singletons_passthrough():
    out = cluster_events([_s("孤立条目")], default_config())
    assert len(out) == 1 and isinstance(out[0], ScoredItem)


def test_respects_cluster_min_size():
    cfg = default_config()
    cfg.cluster_min_size = 3
    items = [_s("同一事件报道", summary="同一事件摘要"),
             _s("同一事件报道", summary="同一事件摘要")]  # 仅 2 条 < min_size=3
    out = cluster_events(items, cfg)
    assert len(out) == 2 and all(isinstance(x, ScoredItem) for x in out)


def test_empty_input():
    assert cluster_events([], default_config()) == []


def test_deterministic_and_order_independent():
    base = [_s("同一事件报道", summary="同一事件摘要"),
            _s("同一事件报道", summary="同一事件摘要"),
            _s("另一无关新闻", summary="完全不同的内容")]
    a = cluster_events(base, default_config())
    b = cluster_events(list(reversed(base)), default_config())
    # 聚类结果集合等价（1 cluster + 1 singleton），且输出按原始语义稳定
    assert len(a) == 2 and len(b) == 2
    a_cluster = [x for x in a if isinstance(x, EventCluster)]
    b_cluster = [x for x in b if isinstance(x, EventCluster)]
    assert len(a_cluster) == 1 and len(b_cluster) == 1
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/unit/cluster/test_event_cluster.py -v`
Expected: FAIL（`ModuleNotFoundError: No module named 'sentiment_thermometer.cluster'`）。

- [ ] **Step 3: 实现 `sentiment_thermometer/cluster/event_cluster.py`**

```python
"""事件聚类（路线 A，抗稀释 v2）。

打分后，对 list[ScoredItem] 按 (event_type, 标题+摘要词形相似度) 聚类：
同一事件被多家不同角度报道 → 塌缩成 1 个 EventCluster，其 materiality=max 主导聚合，
不再被简单平均稀释。

v1 相似度为词形（shingles + jaccard，复用 prep/dedup），不上 embeddings——
保持离线可测、不增依赖。已知限：同义改写（不同措辞的同事件）可能不聚类，
记录于 spec §13；embeddings 留 phase 8。

确定性：union-find 与输入顺序无关；输出按原始下标稳定排序。
"""
from __future__ import annotations
from sentiment_thermometer.models import ScoredItem, EventCluster, make_event_cluster
from sentiment_thermometer.prep.dedup import shingles, jaccard


class _DSU:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:   # 路径压缩
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def _cluster_text(s: ScoredItem) -> str:
    return f"{s.raw.title} {s.summary}".strip()


def _components(entries: list[tuple[int, ScoredItem]], threshold: float, k: int) -> list[list[tuple[int, ScoredItem]]]:
    """对同 event_type 桶内条目按 jaccard ≥ threshold 做连通分量。"""
    n = len(entries)
    dsu = _DSU(n)
    sh = [shingles(_cluster_text(s), k) for _, s in entries]
    for i in range(n):
        for j in range(i + 1, n):
            if jaccard(sh[i], sh[j]) >= threshold:
                dsu.union(i, j)
    groups: dict[int, list[tuple[int, ScoredItem]]] = {}
    for i, entry in enumerate(entries):
        groups.setdefault(dsu.find(i), []).append(entry)
    return list(groups.values())


def cluster_events(scored: list[ScoredItem], cfg) -> list[ScoredItem | EventCluster]:
    min_size = cfg.cluster_min_size
    threshold = cfg.cluster_jaccard_threshold
    k = cfg.cluster_shingle_k

    # 1) 按 event_type 分桶（保留原始下标）
    by_type: dict = {}
    for idx, s in enumerate(scored):
        by_type.setdefault(s.event_type, []).append((idx, s))

    # 2) 桶内连通分量 → 聚类/单例
    tagged: list[tuple[int, ScoredItem | EventCluster]] = []
    for entries in by_type.values():
        for group in _components(entries, threshold, k):
            group.sort(key=lambda os: os[0])          # 成员按原始下标稳定
            members = [s for _, s in group]
            if len(members) >= min_size:
                tagged.append((group[0][0], make_event_cluster(members)))
            else:
                for oi, s in group:
                    tagged.append((oi, s))

    # 3) 按原始下标恢复整体顺序
    tagged.sort(key=lambda t: t[0])
    return [item for _, item in tagged]
```

Create `sentiment_thermometer/cluster/__init__.py` 与 `tests/unit/cluster/__init__.py`（各一行 `# package marker`）。

- [ ] **Step 4: 运行测试，确认通过**

Run: `python -m pytest tests/unit/cluster/test_event_cluster.py -v`
Expected: PASS（7 passed）。

- [ ] **Step 5: 提交**

```bash
git add sentiment_thermometer/cluster/__init__.py sentiment_thermometer/cluster/event_cluster.py tests/unit/cluster/__init__.py tests/unit/cluster/test_event_cluster.py
git commit -m "feat(cluster): cluster_events via event_type+similarity connected components (P4-T6)"
```

---

## Task 7: 接入 `api.read` + 公开导出 + 端到端抗稀释

**Files:**
- Modify: `sentiment_thermometer/api.py`（score→aggregate 之间按 `cfg.cluster_enabled` 接入）
- Modify: `sentiment_thermometer/__init__.py`（导出 `EventCluster`）
- Test: `tests/test_api.py`（追加 `test_read_clusters_same_event_anti_dilution`；既有 2 个非 live 测试保持不变）

**Interfaces:**
- `read(...)` 内部：`scored = score(...)` → `inputs = cluster_events(scored, cfg) if cfg.cluster_enabled else scored` → `aggregate(inputs, ...)`。
- 公开 API 新增导出 `EventCluster`（供 phase 5 报告 / phase 6 评估使用）。

- [ ] **Step 1: 写失败测试（追加到 `tests/test_api.py` 末尾）**

```python
def test_read_clusters_same_event_anti_dilution():
    # 10 条 news「业绩平稳」：标题各异(过 dedup) + 摘要相同(进 cluster) + 1 条 official 重大利空
    summary_ok = "平安银行上半年业绩平稳增长净利润同比上升营收稳定"
    titles = ["新华财经报道", "证券时报观察", "财联社快讯", "中证报评论", "上证报讯",
              "21世纪报道", "第一财经观察", "经济通快讯", "界面新闻讯", "澎湃财经"]
    TS = datetime(2026, 7, 6)
    news = [make_raw_item(title=t, text=summary_ok, url=f"u{i}", source_type="news",
                          source_name="新华财经", timestamp=TS) for i, t in enumerate(titles)]
    official = make_raw_item(title="关于收到立案调查通知的公告", text="公司收到立案调查通知",
                             url="", source_type="official", source_name="巨潮资讯", timestamp=TS)
    reg = {"cn.eastmoney_news": FakeAdapter(news, key="cn.eastmoney_news"),
           "cn.cninfo": FakeAdapter([official], key="cn.cninfo")}
    payload = {"items": [
        *[{"index": i, "sentiment": 0.3, "materiality": 0.3, "event_type": "earnings",
           "theme": "financials", "confidence": 0.8, "summary": summary_ok} for i in range(10)],
        {"index": 10, "sentiment": -0.9, "materiality": 0.95, "event_type": "regulatory",
         "theme": "operations", "confidence": 0.95, "summary": "立案调查"},
    ]}

    cfg_on = default_config()                                   # cluster_enabled=True
    t_on = read(Entity("stock", "000001.SZ", "CN"), TimeWindow(days=7),
                cfg=cfg_on, llm_client=FakeLLMClient(payload),
                as_of=datetime(2026, 7, 7, 12, 0), registry=reg,
                cache=TTLCache(ttl_seconds=60, clock=lambda: 0.0))
    cfg_off = default_config(); cfg_off.cluster_enabled = False
    t_off = read(Entity("stock", "000001.SZ", "CN"), TimeWindow(days=7),
                 cfg=cfg_off, llm_client=FakeLLMClient(payload),
                 as_of=datetime(2026, 7, 7, 12, 0), registry=reg,
                 cache=TTLCache(ttl_seconds=60, clock=lambda: 0.0))

    assert t_on.confidence.sample_n == 2       # 10 条塌缩为 1 簇 + 1 单例
    assert t_off.confidence.sample_n == 11     # 不聚类：11 条原样进聚合
    assert t_on.level < t_off.level            # 抗稀释：聚类后重大利空更主导
    assert t_on.level < 50.0                   # 净利空


def test_event_cluster_is_public_export():
    from sentiment_thermometer import EventCluster
    assert EventCluster is not None
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `python -m pytest tests/test_api.py -v`
Expected: FAIL（新测试因当前 `read()` 不聚类 → `t_on.sample_n == 11` 而非 2；导出测试因未导出而 ImportError；既有 2 个非 live 测试仍 PASS）。

- [ ] **Step 3: 实现（修改 `sentiment_thermometer/api.py`）**

在 `api.py` 顶部 import 区，`from sentiment_thermometer.core.aggregate import aggregate` 这一行**之后**追加：
```python
from sentiment_thermometer.cluster.event_cluster import cluster_events
```
把 `read()` 末尾两行：
```python
    scored = score(raws, entity, llm_client, cfg)
    return aggregate(scored, entity=entity, window=window, as_of=as_of, cfg=cfg)
```
替换为：
```python
    scored = score(raws, entity, llm_client, cfg)
    inputs = cluster_events(scored, cfg) if cfg.cluster_enabled else scored
    return aggregate(inputs, entity=entity, window=window, as_of=as_of, cfg=cfg)
```

- [ ] **Step 4: 实现（修改 `sentiment_thermometer/__init__.py`）**

把 `__init__.py` 的 import 与 `__all__` 改为：
```python
from sentiment_thermometer.api import read
from sentiment_thermometer.entity import Entity, TimeWindow
from sentiment_thermometer.models import Temperature, RawItem, ScoredItem, EventCluster

__all__ = ["read", "Entity", "TimeWindow", "Temperature", "RawItem", "ScoredItem", "EventCluster"]
```

- [ ] **Step 5: 运行测试，确认通过**

Run: `python -m pytest tests/test_api.py -v`
Expected: PASS（既有 2 个非 live + 新增 2 个 = 4 passed，1 个 live skipped）。

- [ ] **Step 6: 全量回归 + 提交**

Run: `python -m pytest -q`
Expected: PASS（phase 0–3 全部 + P4 全部；既有 67 + 新增 ~16，1 skipped）。
```bash
git add sentiment_thermometer/api.py sentiment_thermometer/__init__.py tests/test_api.py
git commit -m "feat(cluster): wire cluster_events into read() + export EventCluster (P4-T7)"
```

---

## 验收（Definition of Done）

- `cluster_events` 纯函数：同 event_type + 标题/摘要相似 → 聚成 `EventCluster`；不同 event_type / 无关事件 → 不聚；`min_size` 以下原样吐 `ScoredItem`；空输入/单条/逆序均确定。
- `aggregate()` 与 `weight()` 经 `AggView` 同时吃 `ScoredItem | EventCluster`，**既有 phase 0–3 全部测试零回归**（`test_aggregate` 9 个、`test_weights` 5 个、`test_api` 既有 2 个全绿）。
- `read(entity, window)` 默认开启聚类（`cluster_enabled=True`）；端到端：10 条同事件 + 1 条重大利空 → 聚类后 level 显著低于不聚类，且净利空（抗稀释可观测）。
- `from sentiment_thermometer import EventCluster` 可用。
- 全量 `pytest -q` 绿（含 1 个 live skipped）。

## 与后续 phase 的衔接

- `EventCluster.members`（留证）与 `source_span`（多样性）为 phase 5 报告渲染、phase 8 校准/阈值调优预留。
- `cluster_*` 旋钮写入 `Config`，phase 6 评估套件可扫描 `cluster_jaccard_threshold` 做敏感性分析。
- 词形相似度的已知限（同义改写不聚类）记录在此处与 `event_cluster.py` docstring；phase 8 可换 embeddings（接口：`_components` 的相似度函数）。
