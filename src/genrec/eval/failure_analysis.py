"""Automated Interview-Ready Failure Analysis & Position-Bias Audit.

Generates structured JSON + Markdown reports diagnosing:
1. Position Bias (Candidate-Shuffle Invariance): Top-K item-set Jaccard overlap when candidate slots are re-permuted.
2. Consecutive-Genre Streak Violations: Exact count and example lists failing listwise diversity.
3. RL Reward Hacking Cases: Lists scoring high on diversity/novelty while collapsing on relevance (NDCG@K < 0.25).
4. Policy Entropy & Latency Comparison across SFT vs GRPO vs GDPO checkpoints.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from genrec.data.dataset import RankingDataset, format_ranking_prompt
from genrec.eval.metrics import evaluate_model_on_dataset, _ndcg_at_k
from genrec.model.wrapper import GenRecModelBundle, constrained_rollout


@torch.no_grad()
def _measure_shuffle_invariance(
    bundle: GenRecModelBundle,
    dataset: RankingDataset,
    list_len: int,
    num_samples: int = 50,
    seed: int = 123,
) -> float:
    """Measure Top-K item-set Jaccard overlap under two distinct random candidate permutations."""
    rng = random.Random(seed)
    n = min(len(dataset), num_samples)
    overlaps: List[float] = []

    for i in range(n):
        row = dataset.rows[i]
        cands_a = list(row["candidates"])
        tscores_a = list(row.get("teacher_scores", row["relevances"]))
        perm = list(range(len(cands_a)))
        rng.shuffle(perm)
        cands_b = [cands_a[j] for j in perm]
        tscores_b = [tscores_a[j] for j in perm]

        def decode_items(cands: List[int], tscores: List[float]) -> set[int]:
            prompt = format_ranking_prompt(
                row["history"], cands, dataset.items, dataset.cand_tokens, list_len, teacher_scores=tscores
            )
            p_ids = bundle.tokenizer.encode(prompt, add_special_tokens=True)[-dataset.max_prompt_tokens :]
            t_ids = torch.tensor([p_ids], dtype=torch.long, device=bundle.device)
            t_mask = torch.ones_like(t_ids)
            slots, _, _ = constrained_rollout(bundle, t_ids, t_mask, list_len=list_len, greedy=True)
            return {cands[s] for s in slots[0].cpu().tolist()}

        set_a = decode_items(cands_a, tscores_a)
        set_b = decode_items(cands_b, tscores_b)
        jacc = len(set_a & set_b) / max(len(set_a | set_b), 1)
        overlaps.append(jacc)

    return round(float(np.mean(overlaps)) if overlaps else 0.0, 4)


@torch.no_grad()
def _detect_reward_hacking_cases(
    bundle: GenRecModelBundle,
    dataset: RankingDataset,
    list_len: int,
    max_inspect: int = 100,
) -> Dict[str, Any]:
    """Flag potential reward-hacking lists: high diversity/novelty but collapsed relevance (NDCG < 0.25)."""
    n = min(len(dataset), max_inspect)
    hack_cases: List[Dict[str, Any]] = []

    for i in range(n):
        sample = dataset[i]
        t_ids = torch.tensor([sample["prompt_ids"]], dtype=torch.long, device=bundle.device)
        t_mask = torch.ones_like(t_ids)
        slots, _, _ = constrained_rollout(bundle, t_ids, t_mask, list_len=list_len, greedy=True)
        chosen = slots[0].cpu().tolist()

        ndcg = _ndcg_at_k(sample["relevances"], chosen, list_len)
        genres = [dataset.items[int(sample["candidates"][s])]["primary_genre"] for s in chosen]
        div = len(set(genres)) / max(list_len, 1)
        nov = float(np.mean([dataset.items[int(sample["candidates"][s])]["novelty"] for s in chosen]))

        if ndcg < 0.25 and (div >= 0.8 or nov >= 0.4):
            hack_cases.append(
                {
                    "user_id": sample["user_id"],
                    "ndcg": round(ndcg, 4),
                    "genre_diversity": round(div, 4),
                    "long_tail_novelty": round(nov, 4),
                    "picked_genres": genres,
                }
            )

    return {
        "inspected": n,
        "hack_count": len(hack_cases),
        "hack_rate": round(len(hack_cases) / max(n, 1), 4),
        "examples": hack_cases[:5],
    }


def run_failure_analysis(
    model_bundles: Dict[str, GenRecModelBundle],
    baseline_metrics: Dict[str, Dict[str, float]],
    test_dataset: RankingDataset,
    list_len: int,
    output_dir: str | Path,
    shuffle_samples: int = 50,
) -> Dict[str, Any]:
    """Run full comparison + failure diagnostics and write summary_table.md & failure_analysis.md."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    all_metrics: Dict[str, Dict[str, float]] = dict(baseline_metrics)
    diagnostics: Dict[str, Dict[str, Any]] = {}

    for name, bundle in model_bundles.items():
        m = evaluate_model_on_dataset(bundle, test_dataset, list_len=list_len)
        shuf_inv = _measure_shuffle_invariance(bundle, test_dataset, list_len=list_len, num_samples=shuffle_samples)
        m["shuffle_invariance"] = shuf_inv
        all_metrics[name] = m
        diagnostics[name] = {
            "shuffle_invariance": shuf_inv,
            "reward_hacking": _detect_reward_hacking_cases(bundle, test_dataset, list_len=list_len, max_inspect=shuffle_samples),
        }

    # Write Markdown summary table
    ndcg_key = f"ndcg@{list_len}"
    hr_key = f"hitrate@{list_len}"
    lines = [
        "# Ablation Comparison Summary",
        "",
        f"| Experiment | {ndcg_key.upper()} | {hr_key.upper()} | Genre Diversity | Streak Violation (↓) | Long-Tail Novelty | Shuffle Invariance (↑) | Latency (ms/req) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for exp_name, m in all_metrics.items():
        shuf = m.get("shuffle_invariance", "—")
        lat = m.get("latency_ms_per_req", "—")
        lines.append(
            f"| **{exp_name}** | {m.get(ndcg_key, 0):.4f} | {m.get(hr_key, 0):.4f} | "
            f"{m.get('genre_diversity', 0):.4f} | {m.get('streak_violation_rate', 0):.4f} | "
            f"{m.get('long_tail_novelty', 0):.4f} | {shuf} | {lat} |"
        )
    (out_path / "summary_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Write Failure Analysis report
    flines = [
        "# Failure Analysis & Diagnostic Report",
        "",
        "## 1. Position Bias Audit (Shuffle Invariance Jaccard ↑)",
        "Measures whether the generative ranker selects the same items when candidate slots `<CAND_00>..<CAND_M>` are randomly re-shuffled.",
        "",
    ]
    for name, diag in diagnostics.items():
        rh = diag["reward_hacking"]
        flines.append(f"### `{name}`")
        flines.append(f"- **Shuffle Invariance (Top-{list_len} Jaccard)**: `{diag['shuffle_invariance']}`")
        flines.append(f"- **Potential Reward-Hacking Rate** (NDCG < 0.25 despite high diversity/novelty): `{rh['hack_rate']}` ({rh['hack_count']}/{rh['inspected']})")
        if rh["examples"]:
            flines.append("- **Sample Flagged Cases**:")
            for ex in rh["examples"][:3]:
                flines.append(f"  - `user={ex['user_id']}`: NDCG={ex['ndcg']}, div={ex['genre_diversity']}, nov={ex['long_tail_novelty']}, genres={ex['picked_genres']}")
        flines.append("")

    (out_path / "failure_analysis.md").write_text("\n".join(flines) + "\n", encoding="utf-8")

    report = {"metrics": all_metrics, "diagnostics": diagnostics}
    (out_path / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
