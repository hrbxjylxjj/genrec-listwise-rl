"""Listwise RecSys Evaluation Metrics & Classical Baseline Evaluators."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from genrec.data.dataset import RankingDataset
from genrec.data.teacher import mmr_rerank
from genrec.model.wrapper import GenRecModelBundle, constrained_rollout
from genrec.rl.rewards import ListwiseRewardEngine


def _ndcg_at_k(relevances: List[float], chosen_slots: List[int], k: int) -> float:
    slots = chosen_slots[:k]
    dcg = sum((2.0 ** float(relevances[s]) - 1.0) / math.log2(rank + 2.0) for rank, s in enumerate(slots))
    ideal = sorted(relevances, reverse=True)[:k]
    idcg = sum((2.0 ** float(r) - 1.0) / math.log2(rank + 2.0) for rank, r in enumerate(ideal))
    return dcg / max(idcg, 1e-8)


def evaluate_predictions(
    samples: List[Dict[str, Any]],
    pred_slot_lists: List[List[int]],
    items: Dict[int, Dict[str, Any]],
    list_len: int = 6,
    ks: Optional[Sequence[int]] = None,
    reward_engine: Optional[ListwiseRewardEngine] = None,
) -> Dict[str, float]:
    """Compute NDCG@k, HitRate@K, listwise diversity, streak rate, novelty, and optional aligned RL reward."""
    eval_ks = sorted({min(int(k), list_len) for k in (ks or [min(3, list_len), list_len])} | {list_len})
    ndcg_by_k: Dict[int, List[float]] = {k: [] for k in eval_ks}
    hrk_list, div_list, streak_hit_list, streak_cnt_list, nov_list, dup_rate_list = [], [], [], [], [], []
    r_tot_list, r_rel_list, r_div_list, r_nov_list = [], [], [], []

    for row, slots in zip(samples, pred_slot_lists):
        cands = row["candidates"]
        rels = row["relevances"]
        k_full = min(list_len, len(slots))
        slots_k = slots[:k_full]

        for k in eval_ks:
            ndcg_by_k[k].append(_ndcg_at_k(rels, slots_k, min(k, k_full)))
        hrk_list.append(1.0 if any(rels[s] > 0 for s in slots_k) else 0.0)

        pgenres = [items[int(cands[s])]["primary_genre"] for s in slots_k]
        div_list.append(len(set(pgenres)) / max(k_full, 1))
        streaks = sum(1 for i in range(1, k_full) if pgenres[i] == pgenres[i - 1])
        streak_hit_list.append(1.0 if streaks > 0 else 0.0)
        streak_cnt_list.append(float(streaks))

        novs = [float(items[int(cands[s])]["novelty"]) for s in slots_k]
        nov_list.append(float(np.mean(novs)) if novs else 0.0)
        dup_rate_list.append(1.0 if len(set(slots_k)) < len(slots_k) else 0.0)

        if reward_engine is not None:
            rb = reward_engine.score_list(cands, rels, slots_k)
            r_tot_list.append(rb.total_weighted)
            r_rel_list.append(rb.relevance)
            r_div_list.append(rb.diversity)
            r_nov_list.append(rb.novelty)

    out: Dict[str, float] = {f"ndcg@{k}": round(float(np.mean(vals)), 4) for k, vals in ndcg_by_k.items()}
    out.update(
        {
            f"hitrate@{list_len}": round(float(np.mean(hrk_list)), 4),
            "genre_diversity": round(float(np.mean(div_list)), 4),
            "streak_violation_rate": round(float(np.mean(streak_hit_list)), 4),
            "avg_streak_count": round(float(np.mean(streak_cnt_list)), 4),
            "long_tail_novelty": round(float(np.mean(nov_list)), 4),
            "duplicate_item_rate": round(float(np.mean(dup_rate_list)), 4),
        }
    )
    if reward_engine is not None:
        out["val_reward_total"] = round(float(np.mean(r_tot_list)), 4)
        out["val_r_rel"] = round(float(np.mean(r_rel_list)), 4)
        out["val_r_div"] = round(float(np.mean(r_div_list)), 4)
        out["val_r_nov"] = round(float(np.mean(r_nov_list)), 4)
    return out


@torch.no_grad()
def evaluate_model_on_dataset(
    bundle: GenRecModelBundle,
    dataset: RankingDataset,
    list_len: int = 6,
    batch_size: int = 8,
    max_samples: Optional[int] = None,
    ks: Optional[Sequence[int]] = None,
    reward_engine: Optional[ListwiseRewardEngine] = None,
) -> Dict[str, float]:
    """Run deterministic greedy constrained decoding over a dataset and compute all metrics."""
    n = len(dataset) if max_samples is None else min(len(dataset), max_samples)
    samples = [dataset[i] for i in range(n)]
    preds: List[List[int]] = []
    entropies: List[float] = []

    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        chunk = samples[start : start + batch_size]
        max_p = max(len(x["prompt_ids"]) for x in chunk)
        pad_id = bundle.tokenizer.pad_token_id
        ids = [[pad_id] * (max_p - len(x["prompt_ids"])) + x["prompt_ids"] for x in chunk]
        masks = [[0] * (max_p - len(x["prompt_ids"])) + [1] * len(x["prompt_ids"]) for x in chunk]

        p_ids = torch.tensor(ids, dtype=torch.long, device=bundle.device)
        p_mask = torch.tensor(masks, dtype=torch.long, device=bundle.device)

        chosen_slots, _, step_ent = constrained_rollout(
            bundle=bundle,
            prompt_ids=p_ids,
            attention_mask=p_mask,
            list_len=list_len,
            greedy=True,
        )
        preds.extend(chosen_slots.cpu().tolist())
        entropies.append(float(step_ent.mean().item()))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    metrics = evaluate_predictions(
        samples, preds, dataset.items, list_len=list_len, ks=ks, reward_engine=reward_engine
    )
    metrics["avg_entropy"] = round(float(np.mean(entropies)) if entropies else 0.0, 4)
    metrics["latency_ms_per_req"] = round(elapsed_ms / max(n, 1), 2)
    return metrics


def evaluate_baselines(
    data_dir: str | Path,
    split: str = "test",
    list_len: int = 6,
    ks: Optional[Sequence[int]] = None,
) -> Dict[str, Dict[str, float]]:
    """Evaluate Exp 0a (Linear Ridge), Exp 0b (Strong HistGBDT Teacher), and Exp 0c (GBDT + MMR)."""
    path = Path(data_dir)
    raw_items = json.loads((path / "items.json").read_text(encoding="utf-8"))
    items = {int(k): v for k, v in raw_items.items()}
    rows = [json.loads(line) for line in (path / f"{split}.jsonl").open("r", encoding="utf-8") if line.strip()]

    ridge_preds = []
    gbdt_preds = []
    mmr_preds = []
    has_ridge = bool(rows and "ridge_scores" in rows[0])
    for row in rows:
        scores = row["teacher_scores"]
        gbdt_preds.append(sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:list_len])
        mmr_preds.append(mmr_rerank(row["candidates"], scores, items, list_len=list_len))
        if has_ridge:
            rscores = row["ridge_scores"]
            ridge_preds.append(sorted(range(len(rscores)), key=lambda i: rscores[i], reverse=True)[:list_len])

    out: Dict[str, Dict[str, float]] = {}
    if has_ridge:
        out["exp0a_ridge_teacher"] = evaluate_predictions(rows, ridge_preds, items, list_len=list_len, ks=ks)
    out["exp0b_gbdt_teacher"] = evaluate_predictions(rows, gbdt_preds, items, list_len=list_len, ks=ks)
    out["exp0c_gbdt_plus_mmr"] = evaluate_predictions(rows, mmr_preds, items, list_len=list_len, ks=ks)
    return out
