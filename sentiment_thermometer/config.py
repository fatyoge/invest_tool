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
    # 事件聚类（phase 4）
    cluster_enabled: bool = True
    cluster_jaccard_threshold: float = 0.5    # 低于 dedup 0.8：合并同事件多角度，非近似转载
    cluster_shingle_k: int = 4
    cluster_min_size: int = 2                 # 成员数 < 此值的同事件组原样吐 ScoredItem 单例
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
