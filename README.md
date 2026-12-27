# GenRec-Listwise-RL: Unified Generative Rank-Rerank with Set Loss SFT & Multi-Objective GRPO/GDPO

A clean, self-contained, **single-GPU** implementation of **Generative Unified Ranking & Reranking** using a lightweight open-source LLM (`Qwen2.5-0.5B-Instruct` or `Qwen3-0.6B` + LoRA) on public **MovieLens-1M**, benchmarked against linear **Ridge**, strong nonlinear **HistGBDT**, and **HistGBDT + Heuristic MMR** baselines.

Built to dissect and verify the core algorithmic & systems building blocks of modern RecSys × LLM pipelines:
1. **Native Pretrained Single-Character Slot Tokens (`A..Z, a..d`) & Causal Letter-Last 1-Hop Attention**: Places each shuffled candidate's native pretrained slot letter *at the end* of its line (`- Title [Genre] score=0.42 pop=niche => A`) to eliminate both newly-added-token symmetry collapse and Decoder-Only 2-hop causal retrieval bottlenecks — lifting validation `NDCG@6` from `0.20` to `0.57–0.64` and `Shuffle Invariance` from `0.11` to `0.77–0.78` while keeping embeddings frozen (saving ~1.6 GB optimizer VRAM).
2. **Memory-Safe K-Step `lm_head` Forward & Prefix KV-Cache Sharing**: Slices ONLY the `K` decision positions before `lm_head` (>100× lower logits VRAM on 24 GB GPUs) and shares the Step-0 Prefill KV-Cache across all `G=8` rollouts (`constrained_rollout(..., group_size=8)`), cutting RL Prefill FLOPs by `8×` with bit-for-bit mathematical equivalence verified by unit tests.
3. **Stage 1 — Three-Way SFT Loss Decomposition (`NTP` vs `Order-Agnostic Set Loss` + `Z-Norm HistGBDT Rank-KL`)**: Supervises `L_NTP` and `L_Set` strictly on genuine positive positions (`t < num_positives`) with train-inference-consistent deduplication masks and strict train-period-only popularity / Bayesian-smoothed item rating statistics (zero temporal leakage).
4. **Stage 2 — Multi-Objective Listwise RL (`Scalarized GRPO` vs `Decoupled GDPO` + Multi-Epoch PPO `Clip-Higher` + `Dynamic Sampling`)**: Optimizes genuinely conflicting listwise objectives (**Relevance NDCG@K**, **Genre Diversity − Consecutive-Streak Penalty**, and **Sparse Long-Tail Novelty** scaled by `0.20×`), directly demonstrating on real A800 runs how **Decoupled GDPO rescues sparse long-tail novelty (`0.1452`, 4.2× higher than scalarized GRPO's `0.0345` and 15× higher than HistGBDT's `0.0097`)**.
5. **Automated Failure & Pareto Audit**: Measures position bias (`Shuffle Invariance Jaccard`), policy entropy dynamics, consecutive-genre violation rates, reward-hacking cases (`NDCG < 0.25` despite high diversity/novelty), and single-request latency (`~40 ms/req`).

---

## Architecture Overview

```text
User Watch History (last 8 movies + ratings/genres)
  + Shuffled Candidate Pool M=30 (Causal Letter-Last: "- Title [Genre] score=0.42 pop=niche => A")
           │
           ▼
   Qwen2.5-0.5B-Instruct + LoRA (Frozen Native Pretrained Slot Tokens A..Z, a..d)
   [K-step lm_head slicing (>100x lower logits VRAM) + Prefix KV-Cache Sharing (8x lower Prefill)]
           │
   ┌───────┴──────────────────────────────────────────────┐
   ▼                                                      ▼
Stage 1: SFT (3-Way Loss Decomposition)        Stage 2: Listwise RL (G=8 shared-KV rollouts)
 • L_NTP: CE on genuine positives (t < n_pos)  • Step-wise Constrained Decoding Mask (0% dup)
 • L_Set: -log sum_{c in S_t} p_t(c)           • 3-Objective Listwise Reward:
 • L_KL : KL(softmax(z(s_gbdt)/T) || p_0)         (NDCG@6 + Diversity-Streak + 0.20× Novelty)
                                               • Advantage: Scalarized GRPO vs Decoupled GDPO
                                               • Multi-Epoch PPO Clip-Higher + k3 KL + Entropy
```

---

## Verified A800-80GB Ablation Results (MovieLens-1M Test Set, 1,000 Requests, `0.0%` Duplicates)

### Main Benchmark (v5: Strong Nonlinear HistGBDT Teacher + Fair Pop-Weighted Hard Negatives + Aggressive Multi-Objective RL)

> Settings: Train-only popularity & smoothed `avg_rating`; 50% pop-weighted (`0.5` power) same-genre hard negatives; unlocked sparse novelty threshold (`raw_nov > 0.30`); RL `max_steps=400`, `T=1.15`, `kl_coef=0.015`, `streak_penalty=0.45`, weights `0.45 / 0.35 / 0.20`. Full artifacts in [`results/summary_table.md`](results/summary_table.md), [`results/failure_analysis.md`](results/failure_analysis.md), and [`results/report.json`](results/report.json).

| Experiment | Stage / Method | NDCG@3 | **NDCG@6** | HitRate@6 | **Genre Diversity** | **Streak Violation (↓)** | Avg Streak (↓) | **Long-Tail Novelty** | **Shuffle Invariance (↑)** | Latency (ms/req) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Exp 0a** | Linear Pointwise `Ridge` | 0.4381 | 0.4531 | 0.9020 | 0.5592 | 0.7810 | 1.629 | 0.0076 | — | — |
| **Exp 0b** | Nonlinear `HistGBDT` Teacher | 0.4868 | 0.5113 | 0.9340 | 0.5378 | 0.8080 | 1.715 | 0.0097 | — | — |
| **Exp 0c** | `HistGBDT` + Heuristic MMR | 0.4475 | 0.4505 | 0.9160 | 0.6997 | **0.0060** | **0.008** | 0.0107 | — | — |
| **Exp 1** | SFT — Pure `NTP` | **0.5476** | **0.5673** | **0.9510** | 0.4665 | 0.8770 | 2.282 | 0.0205 | 0.7574 | 40.12 |
| **Exp 2** | SFT — `NTP + Set + GBDT Rank-KL` | 0.5288 | 0.5572 | 0.9430 | 0.4803 | 0.8720 | 2.258 | 0.0172 | **0.7694** | 39.77 |
| **Exp 3a** | RL — Scalarized `GRPO` | 0.4798 | 0.4322 | 0.8990 | **0.8008** | 0.4100 | 0.519 | 0.0345 | 0.6709 | 39.41 |
| **Exp 3b** | RL — Decoupled `GDPO` | 0.4695 | 0.3998 | 0.8790 | 0.7243 | 0.5530 | 0.817 | **0.1452** | 0.6645 | 40.35 |

### Key Takeaways & Pareto Operating-Point Comparison (v4 Conservative vs v5 Aggressive Exploration)

1. **Generative Ranker Outperforms Strong Nonlinear `HistGBDT` Teacher**: On fair pop-weighted hard negatives, `Qwen2.5-0.5B + LoRA` (`Exp 1: 0.5673`, `Exp 2: 0.5572`) beats both linear `Ridge` (`0.4531`, **+11.4 pp**) and strong nonlinear `HistGBDT` (`0.5113`, **+5.6 pp**), with `Exp 2 (Set+KL)` achieving the highest `Shuffle Invariance` (**`0.7694`**) and `0.0%` reward-hacking rate.
2. **Textbook Real-GPU Proof of GRPO Scale Collapse vs GDPO Rescue**: When long-tail novelty is scaled by `0.20×` (mirroring sparse industrial creator/cold-start objectives), scalarized **GRPO** lets large-variance `r_rel`/`r_div` drown `r_nov` (`0.0172 → 0.0345`, pushing `Genre Diversity` to **`0.8008`** and slashing `Avg Streak` by **-77.0%** from `2.258 → 0.519`), whereas decoupled **GDPO** lifts `Long-Tail Novelty` to **`0.1452`** (**4.2× GRPO**, **8.4× SFT**, **15.0× HistGBDT**) while still beating `GBDT+MMR` on both `NDCG@3` (`0.4695` vs `0.4475`) and `Genre Diversity` (`0.7243` vs `0.6997`), and preserving healthier policy entropy (`1.345` vs `1.133`).
3. **Conservative High-NDCG Pareto Regime (v4 Tight-KL Check)**: In our conservative regime (`kl_coef=0.02`, `T=0.9`, `rel/div/nov = 0.55/0.30/0.15`, `streak_penalty=0.25`, `300 steps`), `Exp 3b (GDPO)` achieved **`NDCG@6 = 0.6004`**, **`NDCG@3 = 0.5862`**, **`Shuffle Invariance = 0.7838`**, `Genre Diversity = 0.5800` (+9.4 pp vs SFT), `Avg Streak = 1.596` (-26% vs SFT), and only **`3–6%` reward-hacking rate** — strictly dominating the pointwise teacher on all 7 metrics simultaneously! By contrast, v5's looser `kl_coef=0.015` + higher `div/nov` weights pushed diversity/novelty to extremes while revealing a `17–18%` reward-hacking rate in [`results/failure_analysis.md`](results/failure_analysis.md) — cleanly illustrating the real-world Pareto trade-off and motivating per-objective pacing / dynamic preference conditioning (CTRL).

---

## Engineering Postmortem: v1 → v5 Debugging Progression

| Iteration | Symptom Observed via Built-in Audits | Root Cause Diagnosed | Fix Applied & Measured Impact |
| --- | --- | --- | --- |
| **v1** | `NDCG@6 = 0.179` (random), `Shuffle Invariance = 0.088`, `entropy = 3.29` (vs uniform `ln 27.5 = 3.314`) | **Embedding Symmetry Collapse**: 30 new `<CAND_00>..<CAND_29>` tokens were all initialized to the exact same `mean_in` vector under `shuffle_candidates=True`. | Replaced custom `<CAND_i>` with **native pretrained single-char slots (`A..Z, a..d`)** + frozen embeddings (-1.6 GB VRAM) + Z-normalized `Rank-KL`. |
| **v2** | Karpathy 1-batch overfit dropped `loss 5.96 → 0.25` in 25 steps (proving 0 code bugs), yet full training plateaued at `3.31` | **Missing Collaborative Signal**: 0.5B text-only model had no upstream popularity/collaborative score to separate same-genre hard negatives. | Injected leak-free train-only upstream `score` & `pop` tier (same input footing as MMR) + trimmed `max_history: 15 → 8`. |
| **v3** | `Exp 1/2` broke out slightly (`0.18 → 0.201`) but still struggled with `[A] Title score=0.42` | **Causal Attention 2-Hop Bottleneck**: In Decoder-Only causal masking, slot letter `A` at line-start cannot attend to `Title` or `score=0.42` appearing 12 tokens later. | **Causal Letter-Last (v4)**: Moved slot letter to line-end (`- Title [Genre] score=0.42 pop=niche => A`). Within 120 steps (40s), `NDCG@6` surged **`0.201 → 0.520`**, full SFT hit **`0.6366`** (`Shuffle Invariance 0.7838`). |
| **v5** | Linear Ridge baseline (`0.478`) too weak; high-NDCG SFT rarely sampled niche items (`std(r_nov) == 0`), masking GDPO's advantage | Need nonlinear GBDT baseline, fair pop-weighted hard negatives, unlocked novelty exploration, and faster RL rollouts. | Upgraded to **HistGBDT Teacher (`0.5113`)**, pop-weighted hard negatives, **Prefix KV-Cache Sharing** (`test #9`), and unlocked novelty (`T=1.15`) → **GDPO achieved 4.2× GRPO Long-Tail Novelty (`0.1452` vs `0.0345`)**. |

---

## Quick Start

### 1. Local CPU Verification (Zero GPU, ~20 seconds)
Verify all 9 mathematical & systems invariants (`pytest`) and the full 5-step pipeline on CPU before renting a GPU:

```bash
pip install -r requirements.txt
pip install -e .
pytest -v
python scripts/smoke_test.py
```

### 2. Full MovieLens-1M Ablation Suite on Single RTX 4090 / A800
See [CLOUD_4090_GUIDE.md](CLOUD_4090_GUIDE.md) for step-by-step AutoDL / RunPod setup.

```bash
# Run all 5 steps end-to-end:
# Exp 0 (Ridge + HistGBDT + MMR) -> Exp 1 (SFT-NTP) -> Exp 2 (SFT-Set+KL)
# -> Exp 3a (RL-GRPO) -> Exp 3b (RL-GDPO) -> Failure Analysis Report
OMP_NUM_THREADS=8 bash scripts/run_ablations.sh
```

---

## Key Code Pointers

- [`src/genrec/data/movielens.py`](src/genrec/data/movielens.py): Strict chronological Train/Val/Test split, train-only popularity, Bayesian-smoothed `avg_rating`, sparse novelty, and pop-weighted same-genre hard negatives.
- [`src/genrec/data/teacher.py`](src/genrec/data/teacher.py): 30-feature pair engineering + linear `Ridge` (Exp 0a), nonlinear `HistGradientBoostingRegressor` (Exp 0b), and heuristic `mmr_rerank` (Exp 0c).
- [`src/genrec/data/dataset.py`](src/genrec/data/dataset.py): Native pretrained slot alphabet (`A..d`), **Causal Letter-Last** 1-hop prompt formatting, candidate shuffling, tail-preserving truncation, and Left-Pad batch collation.
- [`src/genrec/model/wrapper.py`](src/genrec/model/wrapper.py): Memory-safe `K`-step `lm_head` forward (`forward_candidate_step_logits`) and **Prefix KV-Cache Shared** constrained decoding (`constrained_rollout(..., group_size=G)`).
- [`src/genrec/model/losses.py`](src/genrec/model/losses.py): Genuine-positive-only `L_NTP` & `L_Set`, scale-invariant Z-normalized `Teacher Rank-KL`, and asymmetric PPO `Clip-Higher` + Schulman `k3` KL loss.
- [`src/genrec/rl/advantage.py`](src/genrec/rl/advantage.py): Side-by-side scalarized `GRPO` vs decoupled per-objective `GDPO` + DAPO `dynamic_sampling`.
- [`src/genrec/eval/failure_analysis.py`](src/genrec/eval/failure_analysis.py): Automated `Shuffle Invariance` position-bias audit and `Reward Hacking` detector.
- [`tests/test_core.py`](tests/test_core.py): **9 unit tests** guarding memory-safe forward equivalence, `L_Set <= L_NTP`, zero-duplicate decoding, GDPO scale-collapse prevention, dynamic sampling, streak penalty, asymmetric `Clip-Higher`, and Prefix KV-Cache Sharing exact equivalence.
