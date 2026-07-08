# 情绪温度计模块 · 设计文档

- **状态**：Draft（待用户审阅）
- **日期**：2026-07-07
- **来源**：重构自 `raw/idea_20260706.md`（某 B 站视频的 A 股情绪分析系统总结）
- **关联**：本模块未来会作为 MarketGrep 工作台情绪能力的底层引擎（MarketGrep / hover-ticker 属于下一步，不在本 spec 范围）

---

## 1. 背景与动机：为什么不能照搬视频

原视频系统是合格的 Python 教学玩具，但建立在一个**薄弱算法基础**（snowNLP）和一个**危险前提**（情绪→直接买卖）上。本模块按真实投资最佳实践重做，核心重构点：

1. **snowNLP 是错的工具**：它在淘宝电商评论上训练朴素贝叶斯，分布与财经文本完全不同（「净利润同比下降」「被立案调查」「低于预期」会系统性打错分）。→ **改用 LLM** 同时输出情绪 + 事件类型 + 重要性。
2. **情绪→直接买卖是散户陷阱**：消息多已被定价；顶部的利好是卖点、底部的利空是买点；极端情绪是**反向**指标（别人贪婪我恐惧）。naive 策略会在最重要的拐点做反方向。→ 温度计定位为**风险/反向叠加层 + 事件探测器 + 论文重审触发器**，**不是买卖触发器**。
3. **没有基本面锚的情绪是噪音**：脱离估值/生意质量谈情绪无意义。→ 本模块**不替代**基本面分析，只作其输入/叠加层。
4. **简单平均稀释重大事件**：一条「被立案调查」混在 20 条「维持买入」里会被平均掉。→ 按**重要性 × 信源可信度 × 时效**加权，重大事件主导聚合分。
5. **回测方法论硬伤**：前视偏差、无成本、过拟合、单股无组合。→ 评估组件做**轻量、诚实、带成本**的回测，明确标注「探索性非预测」。

### 1.1 值得保留的设计内核
「情绪温度计」定位、多维度主题拆解（情绪来自哪）、信源可信度分层、**情绪分歧度=风险信号**、重试+缓存兜底、用历史验证的本能。

---

## 2. 目标与非目标

### 2.1 目标
- 做一个**通用实体引擎**：输入任意实体（个股 / 板块 / 大盘），输出一个**校准过的情绪温度读数**。
- 评分与聚合核心**实体无关、市场无关**；只有最外层适配器知道具体市场。
- 把视频所有「做对」的支柱立起来：LLM 打分、事件重要性加权、信源可信度分层、分歧度、极端检测、（事件聚类）。
- 提供 Python 库 API + CLI/HTML 预览，未来被 MarketGrep 直接调用。
- 附**评估/回测组件**验证温度信号有效性。

### 2.2 非目标（明确不做）
- **不**做买卖决策引擎 / 自动下单。
- **不**替代基本面分析（估值、生意质量、管理层）。
- **不**保证温度信号能赚钱（回测≠实盘，仅探索性）。
- **不**做交互式 Web 仪表盘应用（那是 MarketGrep 的活）；本模块只出到静态 HTML 报告。

> **范围说明（用户决定）**：本 spec 采用**全量范围**，不做 v1/v2 砍分。第 11 节给出**构建顺序（phase 0→8）**用于执行推进；其中 phase 1–5 完成即有可用温度计，phase 6–8 为增强项。所有功能最终都在范围内。

---

## 3. 核心概念：温度计读什么

温度计的产物是一个结构化对象 `Temperature`，**不是一个孤零零的分数**。读数 = 级别 + 不确定带 + 来源 + 触发，四者缺一不可。

### 3.1 `Temperature` 对象

```python
@dataclass
class Temperature:
    entity: Entity                      # 被测实体
    window: TimeWindow                  # 时间窗
    level: float                        # 0–100，校准过的头条温度
    dispersion: float                   # 0–1，分歧度（情绪方差）
    themes: list[ThemeReading]          # 主题拆解
    extreme: ExtremeFlag | None         # 极端标志（喂给反向/论文触发）
    confidence: Confidence              # 置信元数据
    calibration: CalibrationNote        # 校准方法 + 已知局限
    context: Context | None             # K线/资金流/PE（交叉验证，不进算分）
    generated_at: datetime
    meta: dict
```

| 字段 | 含义 | 为什么必须有 |
|---|---|---|
| `level` | 头条温度，**校准过**（对基线分布映射，非裸平均） | 这是「温度计」而非「打分器」的本质 |
| `dispersion` | 各 item 间情绪方差 | `65且分歧0.1`（坚定乐观）≠ `65且分歧0.6`（多空互博、危险） |
| `themes` | 情绪来自哪（经营/财务/市场/竞争/产品/技术），各带子分+样本量 | 回答「为什么是这个温度」 |
| `extreme` | 是否触及校准极端阈值 + 方向（极度悲观/乐观）+ 强度 | 喂给未来的反向信号 / thesis-tracker |
| `confidence` | 样本量 N、信源构成、时间窗完整度、打折提示 | N 小或信源偏斜 → 低置信，读数要打折 |
| `calibration` | 校准方法与已知局限 | 诚实声明 v1 校准是启发式的 |
| `context` | K线 / 主力资金流 / PE-PB | 只做交叉验证，**不进情绪算分** |

### 3.2 校准哲学（温度计的灵魂）
真实温度计要对参考点校准才有意义。v1 采用**启发式校准**：
- `level_raw ∈ [-1, +1]` 经 S 曲线映射到 `0–100`（中性=50，两端被推向极端）。
- 极端阈值用**滚动基线分位**（默认 p10/p90，可配），使「极度悲观/乐观」跨实体跨时间可比。
- v1.x 再用**人工标注样本 + 历史分布**做真校准；`calibration` 字段诚实记录当前方法与局限。

### 3.3 置信度规则
`confidence` 综合：样本量 N、信源种类数、信源构成是否偏斜（如全是股吧→打折）、时间窗是否完整。N < 阈值或信源单一时，`level` 仍输出但 `confidence.completeness` 标低，报告里显式提示「读数需打折」。

---

## 4. 架构总览

**核心思想**：从「预处理」往上的整条链路**实体无关、市场无关**，只认通用 `RawItem` / `ScoredItem`。只有最底下的适配器层知道 A 股/akshare。**加市场 = 写新适配器，引擎核心一行不动。**

```
┌──────────────────────────────────────────────────────────┐
│  Delivery   read(entity, window) → Temperature            │  公开 API
│             CLI 预览 · HTML 报告 · (未来 MarketGrep 调用)     │
├──────────────────────────────────────────────────────────┤
│  Context    K线 / 资金流 / PE-PB   ← 只做交叉验证，不进情绪算分 │
├──────────────────────────────────────────────────────────┤
│  聚合核心   scored_items + 权重 → Temperature   ★纯函数★    │  通用引擎心脏
│            { level, dispersion, themes, extreme, conf }    │
├──────────────────────────────────────────────────────────┤
│  事件聚类   同事件多源报道 → 聚成 1 个 EventCluster（去重+加权）│  路线 A
├──────────────────────────────────────────────────────────┤
│  打分       LLM 逐条结构化打分（实体无关）                      │
│            { sentiment, materiality, event_type, theme }   │
├──────────────────────────────────────────────────────────┤
│  预处理     文本归一化 · 标题近邻去重（拦转载风暴）              │  实体无关
├──────────────────────────────────────────────────────────┤
│  适配器     实体解析(stock/sector/market→查询) + 抓原始 item  │  ← 可插拔
│            A股: 东财新闻·股吧/雪球·巨潮 | US: finviz·… | KR: …  │
└──────────────────────────────────────────────────────────┘
```

### 4.1 模块/文件布局（单一职责，可独立测试）

```
sentiment_thermometer/
├── __init__.py              # 公开 API: read()
├── api.py                   # read(entity, window) 编排
├── entity.py                # Entity 类型 + 解析器(stock/sector/market→查询)
├── models.py                # RawItem / ScoredItem / EventCluster / Temperature
├── adapters/
│   ├── base.py              # SourceAdapter 接口: fetch(entity, window)→list[RawItem]
│   ├── retry.py             # 指数退避重试 + 缓存兜底（共享）
│   ├── cn/                  # eastmoney_news / social / cninfo
│   ├── us/                  # finviz 等美股新闻/社交源
│   ├── kr/                  # naver(+反盗链代理) 等
│   └── context.py           # K线/资金流/PE（交叉验证）
├── prep/                    # normalize / dedup（标题近邻：shingling+hash）
├── scoring/                 # llm_scorer / prompt / schema（结构化输出契约）
├── cluster/                 # event_cluster（路线 A：事件聚类去重）
├── core/
│   ├── aggregate.py         # ★纯函数 list[ScoredItem|EventCluster]+权重→Temperature
│   ├── weights.py           # 信源可信度 / 时效衰减 / 重要性权重
│   └── calibrate.py         # level 映射 + 极端阈值
├── eval/                    # 评估：spot_check / labeled_sample / price_sanity / backtest
├── report/                  # cli / html
└── config.py                # 阈值/窗口/信源权重/LLM 配置
```

`core/aggregate.py` 是纯函数，不碰网络/LLM，完全可单测——这是整个模块最该稳的部分。

---

## 5. 数据与适配器层

### 5.1 实体解析 `entity.py`
```python
class Entity:
    kind: Literal["stock", "sector", "market"]
    ref: str            # stock: "000001.SZ"；sector: 板块代码/名；market: "A_SHARE"
    market: str         # "CN" / "US" / "KR"

def resolve(entity: Entity, window: TimeWindow) -> list[SourceQuery]:
    # stock  → 直接按代码查各源
    # sector → 成分股聚合 + 板块标签新闻（v1：Top-N 成分股采样）
    # market → 标志性 basket 采样 + 大盘标签新闻（v1：沪深300 采样）
```
> 板块/大盘 v1 用「成分股聚合（采样）」基本版；后续可扩为全成分 + 板块级专属源。

### 5.2 适配器接口 `adapters/base.py`
```python
class SourceAdapter(Protocol):
    market: str
    source_type: Literal["news", "social", "official"]
    def fetch(self, entity: Entity, window: TimeWindow) -> list[RawItem]: ...
```
`RawItem = { text, title, url, source_type, source_name, timestamp, lang, raw_meta }`。

### 5.3 A 股适配器（参考实现）
| 适配器 | 源 | source_type | 备注 |
|---|---|---|---|
| `eastmoney_news` | 东方财富新闻（akshare） | news | 主力新闻流 |
| `social` | 股吧 / 雪球（akshare） | social | 散户情绪，极端/反向信号最直接来源 |
| `cninfo` | 巨潮资讯（akshare） | official | 高可信事件锚 |
| `context` | K线 / 资金流 / PE（akshare） | — | 仅交叉验证 |

### 5.4 美股 / 韩股适配器（接口已就绪，源待实现）
- **US**：finviz / finvizfinance 及美股新闻/社交源（候选源在实现 phase 标定）。
- **KR**：naver finance 等；注意 naver 反盗链，需服务端代理（设 `Referer: finance.naver.com` + UA），失败回退兜底源。
> 本节只锁定接口与候选源，不展开 hover-ticker 相关设计（属下一步）。

### 5.5 容错与去重
- **重试**：指数退避（1s/2s/4s）三次，全失败走**本地缓存兜底**，不因网络抖动崩溃。
- **缓存**：抓取结果按 `entity+window+source` 缓存（TTL 可配），悬停/重复调用秒级响应。
- **去重**：打分前先做**标题近邻去重**（shingling + hash，拦精确/近似转载风暴）；同事件不同角度的去重由第 7 节事件聚类处理。

---

## 6. 打分层 `scoring/`

LLM 逐条给 `RawItem` 打结构化分，输出 `ScoredItem`（实体无关）：

```python
@dataclass
class ScoredItem:
    raw: RawItem
    sentiment: float        # -1..+1
    materiality: float      # 0..1   市场冲击力（重大事件主导聚合）
    event_type: EventType   # earnings/regulatory/management/product/ma/macro/...
    theme: Theme            # 经营/财务/市场/竞争/产品/技术
    entities_mentioned: list[str]
    summary: str            # 一句话
    confidence: float       # 模型自评置信
```

### 6.1 Prompt 设计要点
- 角色：金融舆情分析师。输入：item 文本 + 信源类型 + 实体上下文。
- 要求：判情绪（区分「利好但低于预期」这种陷阱）、评重要性、归类事件与主题、一句话摘要。
- **结构化输出**：强制 JSON schema（`scoring/schema.py`），失败重试，拒绝自由文本。
- **防偏**：prompt 内置「新闻多已定价、勿直接映射买卖」的约束，输出只描述情绪状态不输出买卖建议。

### 6.2 批处理与成本
- 多条 item 合批送 LLM（按 token 上限分批），降调用数。
- LLM 提供商**可配**（Anthropic / 智谱 / 通义 / DeepSeek / 本地），默认见第 12 节决策点。
- 成本敏感时可切「小模型打分 + 大模型抽难案」两级，或本地模型（见 9.3）。

---

## 7. 事件聚类（路线 A，范围内）`cluster/`

打分后，对 `ScoredItem` 按 `(event_type, 主实体, 标题/摘要语义相似度)` 聚类 → `EventCluster`：

```python
@dataclass
class EventCluster:
    event_type: EventType
    sentiment: float          # 聚合情绪
    materiality: float        # 代表性重要性（取 max 或加权）
    item_count: int
    source_span: int          # 覆盖几种信源（多样性加分）
    first_seen: datetime
    summary: str
```

**效果**：同一事件被 10 家不同角度报道 → 聚成 1 个 cluster，其重要性主导聚合，**不再被简单平均稀释**。聚合层既可吃 `list[ScoredItem]`（标题去重后，phase 3），也可吃 `list[EventCluster]`（事件聚类后，phase 4），接口一致。

---

## 8. 聚合核心 `core/`（★纯函数）

输入 `list[ScoredItem | EventCluster]` + 权重，输出 `Temperature`。

### 8.1 权重 `weights.py`
```
w_i = materiality_i × source_cred(source_type) × recency_decay(ts) × novelty_i
```
- `source_cred`：official(1.0) > 主流新闻(0.8) > 行业(0.6) > 自媒体/股吧(0.4)，可配。
- `recency_decay`：随时间窗指数衰减。
- `novelty`：去重幸存者=1，重复转载已被前置去重剔除。

### 8.2 聚合 `aggregate.py`
- `level_raw = Σ(sentiment_i × w_i) / Σ(w_i)` ∈ [-1, +1]。
- `level = calibrate(level_raw)` → 0–100（S 曲线 + 基线分位）。
- `dispersion = weighted_var(sentiment_i)`（分歧度）。
- `themes`：按 theme 分组，各组子 level + 计数 + 代表事件。
- `extreme`：`level < p10` → 极度悲观；`level > p90` → 极度乐观；或 `dispersion > thr` → 高分歧风险。输出方向+强度+触发原因。
- `confidence`：综合 N、信源种类、信源偏斜、窗口完整度。

---

## 9. 交付与集成

### 9.1 公开 API `api.py`
```python
from sentiment_thermometer import read, Entity
t = read(Entity(kind="stock", ref="000001.SZ", market="CN"),
         window=TimeWindow(days=7))
# t.level, t.dispersion, t.themes, t.extreme, t.confidence, t.context
```

### 9.2 预览
- **CLI**：`python -m sentiment_thermometer 000001.SZ --days 7` 终端打印温度读数。
- **HTML 报告**：`report/html.py` 渲染静态页（对标视频可视化，但非交互应用）——级别仪表、分歧带、主题雷达、信源构成、极端标志、新闻列表。

### 9.3 模型选项
- 默认 LLM-API（可配）。成本/隐私敏感时支持**本地模型**适配器（如本地部署的金融情感模型），打分接口不变。

### 9.4 与 MarketGrep 集成（未来）
`read()` 返回的 `Temperature` 即 MarketGrep「情绪」列与「关键驱动」的底层数据源；`extreme` 喂给反向/风险叠加与 thesis-tracker。本 spec 不展开 MarketGrep UI。

---

## 10. 评估组件 `eval/`（验证「做对了」）

| 方法 | 做什么 | 判据 |
|---|---|---|
| `spot_check` | 已知极端事件（立案调查→极度悲观+高重要性；业绩大增→极度乐观） | 读数方向 + 重要性正确 |
| `labeled_sample` | 人工标注 ~50–100 条 item | 打分与人工一致性（相关/准确率）达标 |
| `price_sanity` | 极端读数 vs 后续价格 | 极度悲观常先于反弹、极度乐观常先于回撤？（** sanity 非性证明**） |
| `backtest` | **轻量诚实回测**：极端读数→倾斜/淡化的简单策略，小 basket，**带交易成本**，1–2 策略 | 明确标注「探索性、非预测」 |

> 回测**不**照搬视频 6 策略动物园（易过拟合）。若用户要全套 6 策略，phase 6 再议。

---

## 11. 构建顺序（全量范围，按序推进）

> 全部在范围内；phase 1–5 完成即有可用温度计，6–8 为增强。

| Phase | 内容 | 产出 |
|---|---|---|
| 0 | 脚手架：`models` / `entity` / `config` / 类型契约 | 可编译骨架 |
| 1 | A 股适配器：东财新闻 → 社交 → 巨潮；重试+缓存；标题去重 | 能抓到干净 item 流 |
| 2 | LLM 逐条打分 + prompt/schema + 批处理 | `list[ScoredItem]` |
| 3 | **聚合核心 + 启发式校准 → `Temperature`**（路线 B，标题去重） | **可用的温度计** |
| 4 | 事件聚类（路线 A）接入聚合 | 抗稀释增强 |
| 5 | Context 层（K线/资金流/PE）+ CLI/HTML 报告 | 可看可验 |
| 6 | 评估套件：spot_check / labeled_sample / price_sanity / 轻量回测 | 证明「做对了」 |
| 7 | 美股 / 韩股适配器 + 多市场实体解析 | 全市场覆盖 |
| 8 | 仪表盘富化 / 本地模型适配 / 阈值与校准调优 | 生产化 |

---

## 12. 决策点（待用户拍板 / 审稿时可改）

1. **LLM 提供商**：Anthropic / 智谱 / 通义 / DeepSeek / 本地？默认建议「可配，先接一个最易得的」。
2. **极端阈值**：p10/p90 vs 固定 20/80？v1 先启发式，labeled_sample 后调。
3. **回测策略数**：1–2（推荐）vs 视频全套 6？
4. **板块/大盘实体解析深度**：v1 采样 basket vs 全成分？
5. **HTML 报告 vs 纯 CLI**：phase 5 是否必要？（建议必要，便于肉眼验）

---

## 13. 风险与诚实声明

- **校准是启发式 v1**：真校准需标注数据 + 历史分布；`calibration` 字段如实记录。
- **回测≠实盘**：过去表现不代表未来；评估组件仅探索性。
- **免费源不稳**：重试+缓存兜底，但极端情况可能降级到低置信读数（`confidence` 会标明）。
- **LLM 成本/延迟**：大批量需批处理 + 缓存；本地模型作 fallback。
- **不替代基本面**：温度计是输入/叠加层，不是决策引擎。

---

## 14. 验收标准（DoD）

- `read(stock)` 对已知极端事件读数方向 + 重要性正确（spot_check 全过）。
- `core/aggregate.py` 单测覆盖（纯函数，加权/分歧/极端/置信各路径）。
- A 股三源（新闻/社交/公告）抓取 + 重试缓存 + 去重可用。
- CLI 与 HTML 报告能渲染一个完整 `Temperature`。
- 评估套件至少跑通 spot_check + labeled_sample，结果写入报告。
