# Failure Analysis & Diagnostic Report (v5.1)

## 1. Position Bias Audit (Shuffle Invariance Jaccard ↑)
Measures whether the generative ranker selects the same items when candidate slot letters (`A..d`) are randomly re-shuffled.

### `exp1_sft_ntp`
- **Shuffle Invariance (Top-6 Jaccard)**: `0.7574`
- **Potential Reward-Hacking Rate** (NDCG < 0.25 despite high diversity/novelty): `0.0` (0/100)

### `exp2_sft_set_kl`
- **Shuffle Invariance (Top-6 Jaccard)**: `0.7694`
- **Potential Reward-Hacking Rate** (NDCG < 0.25 despite high diversity/novelty): `0.0` (0/100)

### `exp3a_rl_grpo`
- **Shuffle Invariance (Top-6 Jaccard)**: `0.7726`
- **Potential Reward-Hacking Rate** (NDCG < 0.25 despite high diversity/novelty): `0.0` (0/100)

### `exp3b_rl_gdpo`
- **Shuffle Invariance (Top-6 Jaccard)**: `0.8084`
- **Potential Reward-Hacking Rate** (NDCG < 0.25 despite high diversity/novelty): `0.0` (0/100)
