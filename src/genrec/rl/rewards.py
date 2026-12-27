"""Multi-Objective Listwise Reward Engine.

Computes three genuinely conflicting listwise objectives for an ordered Top-K movie list:
1. Relevance (`r_rel`): Position-discounted NDCG@K against held-out ratings (dense, larger scale).
2. Diversity (`r_div`): Unique primary-genre coverage MINUS explicit consecutive-genre streak penalty
                        (purely listwise — impossible for pointwise models to capture!).
3. Novelty   (`r_nov`): Long-tail niche discovery bonus weighted by relevance or quality
                        (sparse, smaller variance — exposes naive GRPO vs decoupled GDPO!).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List


@dataclass
class RewardBreakdown:
    relevance: float
    diversity: float
    novelty: float
    streak_count: int
    total_weighted: float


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
        k_len = len(chosen_slots)
        if k_len == 0:
            return RewardBreakdown(0.0, 0.0, 0.0, 0, 0.0)

        # 1. Position-discounted NDCG@K
        dcg = 0.0
        for rank, slot in enumerate(chosen_slots):
            rel = float(relevances[slot])
            dcg += (2.0 ** rel - 1.0) / math.log2(rank + 2.0)

        ideal_rels = sorted(relevances, reverse=True)[:k_len]
        idcg = sum((2.0 ** float(r) - 1.0) / math.log2(rank + 2.0) for rank, r in enumerate(ideal_rels))
        r_rel = dcg / max(idcg, 1e-8)

        # 2. Listwise Genre Diversity - Consecutive Primary-Genre Streak Penalty
        primary_genres = [self.items[int(candidates[s])]["primary_genre"] for s in chosen_slots]
        unique_ratio = len(set(primary_genres)) / float(k_len)

        streaks = 0
        for i in range(1, k_len):
            if primary_genres[i] == primary_genres[i - 1]:
                streaks += 1
        r_div = max(0.0, unique_ratio - self.streak_penalty * (streaks / max(k_len - 1, 1)))

        # 3. Sparse Long-Tail Novelty (intentionally smaller scale [0, ~0.25] to mirror real sparse objectives!)
        nov_vals = [float(self.items[int(candidates[s])]["novelty"]) for s in chosen_slots]
        # Scale by 0.25 so raw variance is ~10-20x smaller than r_rel (classic multi-objective scale gap!)
        r_nov = 0.25 * (sum(nov_vals) / float(k_len))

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
