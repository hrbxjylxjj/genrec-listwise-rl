"""Pointwise Teacher (Exp 0a) + Heuristic MMR Diversity Reranker (Exp 0b).

Serves two purposes:
1. Strong classical RecSys baseline (Exp 0a & Exp 0b) to compare against LLM-based SFT & RL;
2. Produces calibrated teacher relevance scores over all M candidates for SFT Rank-KL distillation (Exp 2).
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.linear_model import Ridge


def _extract_pair_features(
    history: List[List[Any]],
    cand_id: int,
    items: Dict[int, Dict[str, Any]],
    genre_vocab: Dict[str, int],
    max_pop: float,
) -> np.ndarray:
    """Fast, domain-meaningful tabular features for (user_history, candidate_item)."""
    cand = items[cand_id]
    cand_genres = set(cand["genres"])
    primary_g = cand["primary_genre"]

    # User genre affinity from history (rating-weighted & recency-weighted)
    genre_total = Counter()
    genre_high = Counter()
    primary_total = Counter()
    recency_score = 0.0
    total_hist = max(len(history), 1)

    for idx, (hid, rating) in enumerate(history):
        hmeta = items[int(hid)]
        rec_w = (idx + 1) / total_hist
        for g in hmeta["genres"]:
            genre_total[g] += 1.0
            if rating >= 4.0:
                genre_high[g] += rec_w
        primary_total[hmeta["primary_genre"]] += 1.0
        if hmeta["primary_genre"] == primary_g:
            recency_score += rec_w * (rating / 5.0)

    overlap_cnt = sum(genre_total[g] for g in cand_genres) / (total_hist * max(len(cand_genres), 1))
    high_aff = sum(genre_high[g] for g in cand_genres) / max(len(cand_genres), 1)
    primary_aff = primary_total[primary_g] / total_hist
    pop_norm = math.log1p(cand["popularity"]) / max(math.log1p(max_pop), 1e-6)
    novelty = float(cand["novelty"])
    hist_mean_rating = float(np.mean([r for _, r in history])) / 5.0 if history else 0.7

    # One-hot primary genre
    g_vec = np.zeros(len(genre_vocab), dtype=np.float32)
    if primary_g in genre_vocab:
        g_vec[genre_vocab[primary_g]] = 1.0

    dense = np.array(
        [
            overlap_cnt,
            high_aff,
            primary_aff,
            recency_score / total_hist,
            pop_norm,
            novelty,
            hist_mean_rating,
            float(len(cand_genres)) / 5.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([dense, g_vec])


def train_and_score_teacher(data_dir: str | Path) -> Dict[str, Any]:
    """Train Pointwise Ridge Teacher on train split and annotate train/val/test with teacher_scores."""
    path = Path(data_dir)
    raw_items = json.loads((path / "items.json").read_text(encoding="utf-8"))
    items = {int(k): v for k, v in raw_items.items()}
    all_genres = sorted({meta["primary_genre"] for meta in items.values()})
    genre_vocab = {g: i for i, g in enumerate(all_genres)}
    max_pop = max((meta["popularity"] for meta in items.values()), default=1)

    def load_split(name: str) -> List[Dict[str, Any]]:
        rows = []
        with (path / f"{name}.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
        return rows

    train_rows = load_split("train")
    val_rows = load_split("val")
    test_rows = load_split("test")

    X_train, y_train = [], []
    for row in train_rows:
        for cid, rel in zip(row["candidates"], row["relevances"]):
            X_train.append(_extract_pair_features(row["history"], int(cid), items, genre_vocab, max_pop))
            y_train.append(float(rel))

    model = Ridge(alpha=1.0)
    model.fit(np.stack(X_train), np.array(y_train, dtype=np.float32))

    # Score all splits and persist updated jsonl with `teacher_scores`
    for split_name, rows in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
        for row in rows:
            feats = np.stack([_extract_pair_features(row["history"], int(cid), items, genre_vocab, max_pop) for cid in row["candidates"]])
            scores = model.predict(feats).tolist()
            row["teacher_scores"] = [round(float(s), 5) for s in scores]
        with (path / f"{split_name}.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {"num_features": int(len(X_train[0])), "train_pairs": len(X_train)}


def mmr_rerank(
    candidates: List[int],
    scores: List[float],
    items: Dict[int, Dict[str, Any]],
    list_len: int,
    lambda_div: float = 0.65,
) -> List[int]:
    """Classical heuristic Maximal Marginal Relevance (MMR) reranker (Exp 0b baseline)."""
    if not candidates:
        return []
    s_arr = np.array(scores, dtype=np.float64)
    s_min, s_max = s_arr.min(), s_arr.max()
    norm_scores = (s_arr - s_min) / (s_max - s_min + 1e-8)

    selected_idx: List[int] = []
    remaining = list(range(len(candidates)))

    for _ in range(min(list_len, len(candidates))):
        best_i = None
        best_val = -1e9
        for i in remaining:
            rel = norm_scores[i]
            if not selected_idx:
                val = rel
            else:
                g_i = set(items[candidates[i]]["genres"])
                pg_i = items[candidates[i]]["primary_genre"]
                # Similarity to already selected items + extra penalty if same primary genre as immediate predecessor
                sims = []
                for j in selected_idx:
                    g_j = set(items[candidates[j]]["genres"])
                    jacc = len(g_i & g_j) / max(len(g_i | g_j), 1)
                    sims.append(jacc)
                max_sim = max(sims)
                streak_pen = 0.35 if items[candidates[selected_idx[-1]]]["primary_genre"] == pg_i else 0.0
                val = lambda_div * rel - (1.0 - lambda_div) * max_sim - streak_pen
            if val > best_val:
                best_val = val
                best_i = i
        selected_idx.append(best_i)
        remaining.remove(best_i)

    return selected_idx
