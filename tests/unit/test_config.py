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
    assert c.cluster_enabled is True
    assert c.cluster_jaccard_threshold == 0.5
    assert c.cluster_shingle_k == 4
    assert c.cluster_min_size == 2
    assert c.llm_temperature == 0.1


def test_config_instances_have_independent_mutable_defaults():
    a, b = default_config(), default_config()
    a.source_credibility["social"] = 0.99
    assert b.source_credibility["social"] == 0.4  # 不共享引用
