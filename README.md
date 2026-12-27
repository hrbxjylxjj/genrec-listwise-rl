# GenRec-Listwise-RL: Unified Generative Rank-Rerank with Set Loss SFT & Multi-Objective GRPO/GDPO

A clean, self-contained, **single-RTX-4090** implementation of **Generative Unified Ranking & Reranking** using a lightweight open-source LLM (`Qwen2.5-0.5B-Instruct` or `Qwen3-0.6B`) on public **MovieLens-1M**.

Built to benchmark and dissect the core algorithmic building blocks of modern RecSys × LLM pipelines:
1. **Candidate Index Token Expansion (`<CAND_00> .. <CAND_29>`)**: Binds each shuffled candidate in the prompt to a single vocabulary token, enabling zero-hallucination constrained decoding and exact probability mass over the candidate pool.
2. **Stage 1 — SFT Loss Decomposition (`NTP` vs `Order-Agnostic Set Loss` + `Teacher Rank-KL`)**: Tests why pure Next-Token Prediction (NTP) underperforms on large candidate pools, and how Set Loss + Pointwise Teacher KL distillation improves Top-K recall and ranking calibration.
3. **Stage 2 — Multi-Objective Listwise RL (`Scalarized GRPO` vs `Decoupled GDPO` + `Clip-Higher` + `Dynamic Sampling`)**: Optimizes genuinely conflicting listwise objectives (**Relevance NDCG@K**, **Genre Diversity & Consecutive-Streak Penalty**, and **Sparse Long-Tail Novelty**) with step-wise constrained decoding masks, directly contrasting naive GRPO scale collapse against decoupled per-objective GDPO normalization.
4. **Automated Failure & Pareto Analysis**: Audits position bias (candidate-shuffle invariance), entropy collapse, consecutive-genre violation rate, reward-hacking cases, and single-request latency.

---

## Architecture Overview

```
User Watch History (last 15 movies + ratings/genres)
  + Shuffled Candidate Pool M=30 (bound to <CAND_00> .. <CAND_29>)
           │
           ▼
   Qwen2.5-0.5B + LoRA (Vocab expanded with M single-token index embeddings)
           │
   ┌───────┴──────────────────────────────────────────────┐
   ▼                                                      ▼
Stage 1: SFT (3-Way Loss Decomposition)        Stage 2: Listwise RL (G=8 rollouts)
 • L_NTP: standard cross-entropy               • Step-wise Constrained Decoding Mask
 • L_Set: -log sum_{c in S_t} p_t(c)           • 3-Objective Listwise Reward:
 • L_KL : KL(softmax(s_teacher/T) || p_1)         (Relevance + Diversity-Streak + Novelty)
                                               • Advantage: GRPO vs Decoupled GDPO
                                               • PPO Clip-Higher + Frozen-Ref KL + Entropy
```

---

## Quick Start

### 1. Local CPU Verification (Zero GPU, ~20 seconds)
Verify the entire pipeline (synthetic data, pointwise teacher, candidate-token model, Set Loss + Rank-KL SFT, constrained-mask GRPO & GDPO, evaluation & failure report) locally before renting a GPU:

```bash
pip install -r requirements.txt
pytest -v
python scripts/smoke_test.py
```

### 2. Full MovieLens-1M Ablation Suite on Single RTX 4090 (~¥15–40 total)
See [CLOUD_4090_GUIDE.md](CLOUD_4090_GUIDE.md) for step-by-step AutoDL / RunPod setup.

```bash
# Run all 5 steps end-to-end:
# Exp 0 (Pointwise Teacher + MMR) -> Exp 1 (SFT-NTP) -> Exp 2 (SFT-Set+KL)
# -> Exp 3a (RL-GRPO) -> Exp 3b (RL-GDPO) -> Failure Analysis Report
bash scripts/run_ablations.sh
```

---

## Experiment Matrix (Fill in after your 4090 run)

| Experiment | Stage / Method | NDCG@6 | HitRate@6 | Genre Diversity | Consecutive Streak Rate (↓) | Long-Tail Novelty | Shuffle Invariance (↑) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Exp 0a** | Pointwise Ridge/MLP Teacher | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | — |
| **Exp 0b** | Pointwise Teacher + Heuristic MMR | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | — |
| **Exp 1** | SFT — Pure `NTP` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| **Exp 2** | SFT — `NTP + Set Loss + Rank-KL` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| **Exp 3a** | RL — Multi-Objective `GRPO` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| **Exp 3b** | RL — Multi-Objective `GDPO` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

---

## Key Code Pointers

- `src/genrec/model/losses.py`: Order-agnostic `Set Loss`, `Teacher Rank-KL`, and `PPO-Clip` policy loss.
- `src/genrec/model/wrapper.py`: Candidate index token expansion (`<CAND_00>`..`<CAND_29>`) and step-wise constrained decoding mask (zero duplicate / zero illegal tokens).
- `src/genrec/rl/rewards.py`: Multi-objective listwise reward engine (position-discounted NDCG + genre diversity minus consecutive-streak penalty + sparse long-tail novelty).
- `src/genrec/rl/advantage.py`: Side-by-side `GRPO` (scalarized Z-score) vs `GDPO` (per-objective independent Z-score) + DAPO dynamic sampling.
- `src/genrec/eval/failure_analysis.py`: Automated diagnostic report covering shuffle invariance (position bias), entropy dynamics, streak violations, and reward-hacking cases.
