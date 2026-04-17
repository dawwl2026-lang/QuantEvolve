"""
Stage 1: Diversified Planning Initialization

Generates multiple semantically diverse initial hypotheses for A-share alpha factors.
Each hypothesis covers a different region of the factor search space.
"""

from typing import List, Dict

from loguru import logger

from quantevolve.llm.client import LLMClient
from quantevolve.realization.operator_library import get_operator_catalog_text


SYSTEM_PROMPT = """你是一位资深的A股量化研究员，专注于alpha因子挖掘。
你的任务是根据给定的研究方向，生成多个语义和结构上有差异的初始假设。

重要规则：
1. 每个假设必须在语义上有明显区别——覆盖不同的市场现象
2. 假设应跨越不同的时间尺度（日内模式、多日动量、周度反转、月度趋势等）
3. 使用不同的数据字段（价格、成交量、成交额、换手率、OHLC价差等）
4. 结构复杂度要有差异——有简单的也有复合的
5. 每个假设必须有金融直觉支撑——解释为什么它可能有效
6. 必须考虑A股市场特有的微观结构：T+1交易制度、涨跌停板(±10%/±20%)、散户占比高、
   板块轮动效应、北向资金影响、打板/涨停溢价等

{operator_catalog}

可用数据字段:
- 量价 (始终可用): open, high, low, close, volume, amount, turnover
- 基本面 (仅当 enable_fundamental=true 时可用):
  pe_ttm (市盈率TTM), pe_static (静态市盈率), pb (市净率), ps (市销率),
  total_mv (总市值), float_mv (流通市值)

输出JSON格式：
{{
  "hypotheses": [
    {{
      "id": "H1",
      "name": "简短描述性名称",
      "category": "momentum|mean_reversion|volatility|volume|microstructure|cross_sectional|liquidity|sentiment|valuation|size|quality|value_momentum",
      "time_horizon": "short(1-5d)|medium(5-20d)|long(20-60d)",
      "description": "详细的假设描述及金融直觉",
      "key_operators": ["op1", "op2"],
      "fields_used": ["close", "volume"],
      "expected_mechanism": "为什么这个因子能预测收益"
    }}
  ]
}}"""

USER_PROMPT = """研究方向：{direction}
基本面字段 (enable_fundamental): {fundamental_hint}

请生成恰好 {n} 个多样化的A股alpha因子假设。
确保在以下维度上最大化多样性：
- 市场现象（动量、反转、波动率、流动性、微观结构、资金流、情绪{valuation_hint}）
- 时间尺度（短期/中期/长期）
- 使用的数据字段（close、volume、amount、turnover、high-low价差、open-close缺口{fundamental_fields}）
- 结构复杂度（简单单算子到复杂多算子组合）

注意A股特有的alpha来源：
- 涨跌停板效应（涨停溢价、跌停折价）
- 换手率异常（异常高换手率往往预示反转）
- 量价背离（价涨量缩、价跌量增）
- 日内波动模式（振幅、上下影线比例）
{fundamental_guidance}
这些假设将作为进化优化的起点，多样性比单个假设的质量更重要。
每个假设必须在 "fields_used" 里明确列出它依赖的数据字段, 以便引擎加载对应面板。"""


class DiversifiedPlanner:
    """Generates diverse initial hypotheses for A-share factor mining."""

    def __init__(self, llm: LLMClient, enable_fundamental: bool = False,
                 enable_flow: bool = False):
        self.llm = llm
        self.enable_fundamental = enable_fundamental
        self.enable_flow = enable_flow

    def generate_hypotheses(self, direction: str, n: int = 10) -> List[Dict]:
        """Generate n diverse hypotheses from a research direction."""
        logger.info(f"Generating {n} diverse hypotheses for: {direction}")

        if self.enable_fundamental:
            fundamental_hint = "是 (可以使用 pe_ttm/pb/ps/total_mv/float_mv)"
            valuation_hint = "、估值、规模、质量"
            fundamental_fields = "、pe_ttm、pb、ps、total_mv"
            fundamental_guidance = (
                "\n开启了基本面字段, 请至少生成 2-3 个基本面相关假设:\n"
                "- 估值类: 低估值反转、EP/BP 截面排序、估值-动量复合\n"
                "- 规模类: 小盘股效应、市值分层\n"
                "- 质量类: 估值+趋势一致性、基本面改善+价格确认\n"
            )

        if self.enable_flow:
            fundamental_hint += " + 北向资金 (northbound_hold_pct/northbound_chg_pct)"
            valuation_hint += "、资金流"
            fundamental_fields += "、northbound_hold_pct、northbound_chg_pct"
            fundamental_guidance += (
                "\n开启了北向资金字段, 请生成 1-2 个资金流假设:\n"
                "- 北向增持动量: 北向资金持续增持的股票未来表现更好\n"
                "- 北向共识+估值: 北向重仓且低估值的股票\n"
                "⚠ 北向数据在 2024-08 后为 NaN, 用 .fillna(0) 处理\n"
            )
        else:
            fundamental_hint = "否 (仅量价数据)"
            valuation_hint = ""
            fundamental_fields = ""
            fundamental_guidance = ""

        system = SYSTEM_PROMPT.format(operator_catalog=get_operator_catalog_text())
        user = USER_PROMPT.format(
            direction=direction, n=n,
            fundamental_hint=fundamental_hint,
            valuation_hint=valuation_hint,
            fundamental_fields=fundamental_fields,
            fundamental_guidance=fundamental_guidance,
        )

        result = self.llm.generate_json_with_system(system, user, temperature=0.9)
        hypotheses = result.get("hypotheses", [])

        if len(hypotheses) < n:
            logger.warning(f"Generated only {len(hypotheses)}/{n} hypotheses, retrying for more")
            extra = self._generate_additional(direction, n - len(hypotheses), hypotheses)
            hypotheses.extend(extra)

        for i, h in enumerate(hypotheses):
            h["id"] = f"H{i+1}"

        logger.info(f"Generated {len(hypotheses)} hypotheses across categories: "
                     f"{set(h.get('category', '?') for h in hypotheses)}")
        return hypotheses[:n]

    def _generate_additional(self, direction: str, n: int, existing: List[Dict]) -> List[Dict]:
        """Generate additional hypotheses different from existing ones."""
        existing_desc = "\n".join(f"- {h['name']}: {h['description'][:100]}" for h in existing)

        user = f"""研究方向：{direction}

以下假设已经生成：
{existing_desc}

请再生成 {n} 个与上述完全不同的假设。
聚焦于尚未被探索的类别和机制。"""

        system = SYSTEM_PROMPT.format(operator_catalog=get_operator_catalog_text())
        result = self.llm.generate_json_with_system(system, user, temperature=0.95)
        return result.get("hypotheses", [])
