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
    lines = [SYSTEM_PROMPT, JSON_CONTRACT, "", "待分析条目（实体: %s %s）：" % (entity.kind, entity.ref)]
    for i, it in enumerate(items):
        lines.append("[%d] source_type=%s | %s" % (i, it.source_type, (it.text or it.title)))
    user_text = "\n".join(lines)
    return [
        {"role": "system", "content": "\n".join([SYSTEM_PROMPT, JSON_CONTRACT])},
        {"role": "user", "content": user_text},
    ]
