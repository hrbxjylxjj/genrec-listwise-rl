"""MovieLens-1M downloader/parser + deterministic synthetic dataset generator.

Creates chronological user ranking sessions with STRICT temporal isolation:
- User history, val window, and test window are split chronologically FIRST;
- Global item popularity, long-tail novelty, and negative-sampling probabilities are computed
  STRICTLY from training-period interactions (zero val/test temporal leakage!).
"""

from __future__ import annotations

import json
import math
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import requests

ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"

SYNTHETIC_GENRES = [
    "Action",
    "Comedy",
    "Drama",
    "Sci-Fi",
    "Thriller",
    "Romance",
    "Documentary",
    "Animation",
]


def download_movielens_1m(raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    extracted = raw_dir / "ml-1m"
    if (extracted / "ratings.dat").exists() and (extracted / "movies.dat").exists():
        return extracted

    zip_path = raw_dir / "ml-1m.zip"
    if not zip_path.exists():
        print(f"[Data] Downloading MovieLens-1M from {ML1M_URL} ...")
        resp = requests.get(ML1M_URL, timeout=120)
        resp.raise_for_status()
        zip_path.write_bytes(resp.content)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(raw_dir)
    return extracted


def _parse_movielens_1m(ml_dir: Path) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, List[Tuple[int, float, int]]]]:
    items: Dict[int, Dict[str, Any]] = {}
    with (ml_dir / "movies.dat").open("r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) != 3:
                continue
            mid = int(parts[0])
            title = parts[1]
            genres = parts[2].split("|")
            items[mid] = {
                "item_id": mid,
                "title": title,
                "genres": genres,
                "primary_genre": genres[0],
            }

    user_events: Dict[int, List[Tuple[int, float, int]]] = defaultdict(list)
    with (ml_dir / "ratings.dat").open("r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) != 4:
                continue
            uid, mid, rating, ts = int(parts[0]), int(parts[1]), float(parts[2]), int(parts[3])
            if mid in items:
                user_events[uid].append((mid, rating, ts))

    for uid in user_events:
        user_events[uid].sort(key=lambda x: x[2])
    return items, user_events


def _generate_synthetic_catalog_and_events(
    num_users: int = 120,
    num_items: int = 180,
    seed: int = 42,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[int, List[Tuple[int, float, int]]]]:
    """Generate a realistic synthetic MovieLens-like catalog with head/tail popularity skew."""
    rng = np.random.default_rng(seed)
    items: Dict[int, Dict[str, Any]] = {}
    item_pop = rng.pareto(1.4, size=num_items) + 0.1
    item_pop = item_pop / item_pop.sum()

    for mid in range(1, num_items + 1):
        g1 = SYNTHETIC_GENRES[int(rng.integers(0, len(SYNTHETIC_GENRES)))]
        g2 = SYNTHETIC_GENRES[int(rng.integers(0, len(SYNTHETIC_GENRES)))]
        genres = [g1] if g1 == g2 else [g1, g2]
        year = int(rng.integers(1985, 2024))
        items[mid] = {
            "item_id": mid,
            "title": f"{g1} Story #{mid} ({year})",
            "genres": genres,
            "primary_genre": g1,
        }

    user_events: Dict[int, List[Tuple[int, float, int]]] = {}
    all_mids = np.arange(1, num_items + 1)
    for uid in range(1, num_users + 1):
        fav_genres = set(rng.choice(SYNTHETIC_GENRES, size=2, replace=False).tolist())
        weights = np.array(
            [
                item_pop[m - 1] * (4.0 if items[m]["primary_genre"] in fav_genres else 0.7)
                for m in all_mids
            ],
            dtype=np.float64,
        )
        weights /= weights.sum()
        n_inter = int(rng.integers(28, 42))
        chosen = rng.choice(all_mids, size=n_inter, replace=False, p=weights)
        events = []
        for idx, mid in enumerate(chosen):
            mid_int = int(mid)
            is_fav = items[mid_int]["primary_genre"] in fav_genres
            rating = (
                float(rng.choice([4.0, 5.0], p=[0.45, 0.55]))
                if is_fav
                else float(rng.choice([2.0, 3.0, 4.0], p=[0.35, 0.45, 0.20]))
            )
            events.append((mid_int, rating, 1_000_000 + idx * 100))
        user_events[uid] = events

    return items, user_events


def build_ranking_samples(
    dataset: str = "movielens-1m",
    raw_dir: str | Path = "data/raw",
    out_dir: str | Path = "data/processed",
    num_candidates: int = 30,
    list_len: int = 6,
    max_history: int = 15,
    min_user_interactions: int = 25,
    max_train_samples: Optional[int] = 8000,
    max_val_samples: Optional[int] = 1000,
    max_test_samples: Optional[int] = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build chronological train/val/test candidate-pool ranking sessions with zero temporal leakage."""
    rng = np.random.default_rng(seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if dataset == "synthetic":
        items, user_events = _generate_synthetic_catalog_and_events(seed=seed)
    elif dataset == "movielens-1m":
        ml_dir = download_movielens_1m(Path(raw_dir))
        items, user_events = _parse_movielens_1m(ml_dir)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    # Step 1: Chronologically partition per-user events BEFORE computing any item statistics.
    # - Last `window` (= list_len + 4) events -> test window
    # - Preceding `window` events -> val window
    # - Everything strictly before val & test -> train-only interactions (used for popularity/novelty)
    window = list_len + 4
    uids = sorted(user_events.keys())
    rng.shuffle(uids)

    train_pop_counter: Counter[int] = Counter()
    train_rating_sum: Dict[int, float] = defaultdict(float)
    global_rating_sum = 0.0
    global_rating_cnt = 0
    eligible_uids: List[int] = []
    for uid in uids:
        events = user_events[uid]
        if len(events) < max(min_user_interactions, max_history + window):
            continue
        eligible_uids.append(uid)
        train_cutoff = max(0, len(events) - 2 * window) if len(events) >= max_history + 2 * window else len(events) - window
        for mid, rating, _ in events[:train_cutoff]:
            train_pop_counter[mid] += 1
            train_rating_sum[mid] += float(rating)
            global_rating_sum += float(rating)
            global_rating_cnt += 1

    # Step 2: Compute item popularity, smoothed avg_rating & long-tail novelty strictly from training-period counts
    global_mean_rating = global_rating_sum / max(global_rating_cnt, 1)
    max_log_pop = math.log1p(max(train_pop_counter.values()) if train_pop_counter else 1)
    genre_to_items: Dict[str, List[int]] = defaultdict(list)
    for mid, meta in items.items():
        cnt = train_pop_counter.get(mid, 0)
        raw_nov = 1.0 - (math.log1p(cnt) / max(max_log_pop, 1e-6))
        meta["popularity"] = int(cnt)
        # Bayesian-smoothed item average rating (strictly train-period-only, zero temporal leakage)
        meta["avg_rating"] = round(float((train_rating_sum.get(mid, 0.0) + 5.0 * global_mean_rating) / (cnt + 5.0)), 4)
        # Sparse right-skewed novelty: top ~70% head items get 0.0, bottom ~30% long-tail items get (0, 1.0]
        meta["novelty"] = round(float(max(0.0, (raw_nov - 0.30) / 0.70)), 4)
        genre_to_items[meta["primary_genre"]].append(mid)

    all_item_ids = list(items.keys())
    pop_probs = np.array([(train_pop_counter.get(m, 0) + 1) ** 0.75 for m in all_item_ids], dtype=np.float64)
    pop_probs /= pop_probs.sum()

    def make_sample(
        uid: int,
        history: List[Tuple[int, float, int]],
        future_window: List[Tuple[int, float, int]],
        seen_set: set[int],
    ) -> Optional[Dict[str, Any]]:
        positives = [ev for ev in future_window if ev[1] >= 4.0]
        if len(positives) < 2:
            return None
        positives.sort(key=lambda x: (-x[1], x[2]))
        pos_selected = positives[:list_len]
        pos_ids = [ev[0] for ev in pos_selected]
        pos_ratings = {ev[0]: ev[1] for ev in pos_selected}

        exclude = seen_set.union(pos_ids)
        need_neg = num_candidates - len(pos_ids)
        neg_ids: List[int] = []
        used_neg: set[int] = set()

        fav_genres = list({items[m]["primary_genre"] for m in pos_ids})
        hard_pool = [m for g in fav_genres for m in genre_to_items[g] if m not in exclude]
        if hard_pool:
            n_hard = min(need_neg // 2, len(hard_pool))
            # Popularity-weighted (0.5 power) hard negatives avoid uniform ultra-obscure shortcuts
            hard_w = np.array([(train_pop_counter.get(m, 0) + 1) ** 0.5 for m in hard_pool], dtype=np.float64)
            hard_w /= hard_w.sum()
            chosen_hard = rng.choice(hard_pool, size=n_hard, replace=False, p=hard_w).tolist()
            for m in chosen_hard:
                if m not in used_neg:
                    neg_ids.append(int(m))
                    used_neg.add(int(m))

        while len(neg_ids) < need_neg:
            batch_draw = rng.choice(all_item_ids, size=(need_neg - len(neg_ids)) * 2, replace=True, p=pop_probs)
            for m in batch_draw:
                m_int = int(m)
                if m_int not in exclude and m_int not in used_neg:
                    neg_ids.append(m_int)
                    used_neg.add(m_int)
                    if len(neg_ids) == need_neg:
                        break

        candidates = pos_ids + neg_ids
        rng.shuffle(candidates)

        # Target slots of length `list_len`: true positives first (sorted by rating desc).
        # Tail slots (t >= num_positives) are padded ONLY for fixed tensor shape and are masked out of SFT NTP/Set loss.
        ordered_targets = list(pos_ids)
        if len(ordered_targets) < list_len:
            for nid in neg_ids:
                ordered_targets.append(nid)
                if len(ordered_targets) == list_len:
                    break

        relevances = [
            1.0 if (cid in pos_ratings and pos_ratings[cid] >= 5.0)
            else 0.7 if (cid in pos_ratings and pos_ratings[cid] >= 4.0)
            else 0.0
            for cid in candidates
        ]

        return {
            "user_id": uid,
            "history": [[int(m), float(r)] for m, r, _ in history[-max_history:]],
            "candidates": candidates,
            "relevances": relevances,
            "target_items": ordered_targets,
            "num_positives": len(pos_ids),
        }

    train_samples: List[Dict[str, Any]] = []
    val_samples: List[Dict[str, Any]] = []
    test_samples: List[Dict[str, Any]] = []

    for uid in eligible_uids:
        events = user_events[uid]

        # Test sample (strictly last `window` events)
        test_hist = events[:-window]
        test_fut = events[-window:]
        s_test = make_sample(uid, test_hist, test_fut, {m for m, _, _ in test_hist})
        if s_test is not None:
            test_samples.append(s_test)

        # Val sample (preceding `window` events) + Train sliding windows
        if len(events) >= max_history + 2 * window:
            val_hist = events[: -2 * window]
            val_fut = events[-2 * window : -window]
            s_val = make_sample(uid, val_hist, val_fut, {m for m, _, _ in val_hist})
            if s_val is not None:
                val_samples.append(s_val)

            train_end = len(events) - 2 * window
            cursor = train_end
            per_user_cnt = 0
            while cursor >= max_history + window and per_user_cnt < 3:
                tr_hist = events[: cursor - window]
                tr_fut = events[cursor - window : cursor]
                s_tr = make_sample(uid, tr_hist, tr_fut, {m for m, _, _ in tr_hist})
                if s_tr is not None:
                    train_samples.append(s_tr)
                    per_user_cnt += 1
                cursor -= window

    rng.shuffle(train_samples)
    rng.shuffle(val_samples)
    rng.shuffle(test_samples)

    if max_train_samples is not None:
        train_samples = train_samples[:max_train_samples]
    if max_val_samples is not None:
        val_samples = val_samples[:max_val_samples]
    if max_test_samples is not None:
        test_samples = test_samples[:max_test_samples]

    (out_path / "items.json").write_text(json.dumps({str(k): v for k, v in items.items()}, ensure_ascii=False), encoding="utf-8")
    for split_name, split_data in [("train", train_samples), ("val", val_samples), ("test", test_samples)]:
        with (out_path / f"{split_name}.jsonl").open("w", encoding="utf-8") as f:
            for row in split_data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "dataset": dataset,
        "num_items": len(items),
        "train": len(train_samples),
        "val": len(val_samples),
        "test": len(test_samples),
        "num_candidates": num_candidates,
        "list_len": list_len,
        "popularity_source": "train_period_only",
    }
    (out_path / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
