"""多目标 Listwise 奖励引擎（RL 里的“裁判 / 打分器”）。

【为什么要设计这三个目标？】
在真实推荐混排里，如果只优化单一点击/相关度，模型会排出一整屏高度雷同的热门爆款；
这里构造 3 个真实互相冲突的目标，用来检验多目标 RL（GRPO vs GDPO）的权衡能力：
1. 相关性（r_rel）：带位置折扣的 NDCG@K（越靠前的坑位权重越大，数值范围 [0, 1]，稠密且方差较大）。
2. 列表多样性（r_div）：品类覆盖率 - 连续同品类惩罚（例如连出 2 个 Action 电影直接扣分！
   注意：这是纯 Listwise 目标，单点 Pointwise 精排模型完全感知不到“上一坑排了什么”）。
3. 长尾新颖度（r_nov）：推荐小众冷门优质电影的奖励（故意缩放到 [0, 0.25] 模拟线上稀疏约束/小量纲目标，
   用来直观暴露“标量化 GRPO 淹没小目标”与“GDPO 分目标标准化救活小目标”的差别！）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class RewardBreakdown:
    """单条采样列表的分项得分明细（方便训练日志监控每个目标有没有顾此失彼）。"""

    relevance: float      # 相关性得分 (NDCG@K)
    diversity: float      # 列表多样性得分 (品类占比 - 连续同品类惩罚)
    novelty: float        # 稀疏长尾新颖度得分 (已按 0.25 缩放模拟小量纲目标)
    streak_count: int     # 连续出现相同主品类的次数（0 表示完美打散）
    total_weighted: float # 按权重加权后的总分（同时也用于验证集选 Best Checkpoint）


class ListwiseRewardEngine:
    def __init__(
        self,
        items: Dict[int, Dict[str, Any]],
        weights: Dict[str, float],
        streak_penalty: float = 0.25,
    ) -> None:
        self.items = items
        self.weights = {
            "relevance": float(weights.get("relevance", 0.55)),
            "diversity": float(weights.get("diversity", 0.30)),
            "novelty": float(weights.get("novelty", 0.15)),
        }
        self.streak_penalty = float(streak_penalty)

    def score_list(
        self,
        candidates: List[int],
        relevances: List[float],
        chosen_slots: List[int],
    ) -> RewardBreakdown:
        """给 Actor 排出来的一条有序 Top-K 列表打出 3 个维度的分。"""
        k_len = len(chosen_slots)
        if k_len == 0:
            return RewardBreakdown(0.0, 0.0, 0.0, 0, 0.0)

        # 1. 位置折扣相关性 NDCG@K
        # 排在第 0 坑的权重是 1/log2(2)=1.0，第 5 坑降到 1/log2(7)=0.356，逼模型把最准的放最前面
        dcg = 0.0
        for rank, slot in enumerate(chosen_slots):
            rel = float(relevances[slot])
            dcg += (2.0 ** rel - 1.0) / math.log2(rank + 2.0)

        # 理想排序（把候选池里最相关的 K 个排最前面）对应的最大可能 DCG，用作归一化分母
        ideal_rels = sorted(relevances, reverse=True)[:k_len]
        idcg = sum((2.0 ** float(r) - 1.0) / math.log2(rank + 2.0) for rank, r in enumerate(ideal_rels))
        r_rel = dcg / max(idcg, 1e-8)

        # 2. 列表级品类多样性 − 连续同品类惩罚（加 Relevance Gate 防垃圾大杂烩刷分！）
        # 当相关性 r_rel=1.0 时门控系数为 1.0；当 r_rel=0.0（全选无关负样本）时门控系数降为 0.20，
        # 彻底堵死“随便凑 6 个不同品类负样本白拿多样性满分”的 Reward Hacking 漏洞！
        primary_genres = [self.items[int(candidates[s])]["primary_genre"] for s in chosen_slots]
        unique_ratio = len(set(primary_genres)) / float(k_len)

        streaks = 0
        for i in range(1, k_len):
            if primary_genres[i] == primary_genres[i - 1]:
                streaks += 1
        raw_div = max(0.0, unique_ratio - self.streak_penalty * (streaks / max(k_len - 1, 1)))
        r_div = raw_div * (0.20 + 0.80 * r_rel)

        # 3. 相关性门控稀疏长尾新颖度（只给“用户真喜欢的长尾好片”发全额奖，冷门负样本仅给 0.05×！）
        # 保留 0.20 尺度缩放以模拟真实推荐“稠密主指标 vs 稀疏生态目标”的量纲差，检验 GDPO vs GRPO
        gated_nov_vals = [
            float(self.items[int(candidates[s])]["novelty"]) * (1.0 if float(relevances[s]) > 0.0 else 0.05)
            for s in chosen_slots
        ]
        r_nov = 0.20 * (sum(gated_nov_vals) / float(k_len))

        total = (
            self.weights["relevance"] * r_rel
            + self.weights["diversity"] * r_div
            + self.weights["novelty"] * r_nov
        )
        return RewardBreakdown(
            relevance=r_rel,
            diversity=r_div,
            novelty=r_nov,
            streak_count=streaks,
            total_weighted=total,
        )
