# Failure Analysis & Diagnostic Report (v5)

## 1. Position Bias Audit (Shuffle Invariance Jaccard ↑)
Measures whether the generative ranker selects the same items when candidate slots `A..d` are randomly re-shuffled.

### `exp1_sft_ntp`
- **Shuffle Invariance (Top-6 Jaccard)**: `0.7574`
- **Potential Reward-Hacking Rate** (NDCG < 0.25 despite high diversity/novelty): `0.0` (0/100)

### `exp2_sft_set_kl`
- **Shuffle Invariance (Top-6 Jaccard)**: `0.7694`
- **Potential Reward-Hacking Rate** (NDCG < 0.25 despite high diversity/novelty): `0.0` (0/100)

### `exp3a_rl_grpo`
- **Shuffle Invariance (Top-6 Jaccard)**: `0.6709`
- **Potential Reward-Hacking Rate** (NDCG < 0.25 despite high diversity/novelty): `0.17` (17/100)
- **Sample Flagged Cases**:
  - `user=5566`: NDCG=0.1943, div=1.0, nov=0.0401, genres=['Action', 'Animation', 'Comedy', 'Documentary', 'Adventure', 'Horror']
  - `user=4343`: NDCG=0.0, div=0.8333, nov=0.0, genres=['Western', "Children's", 'Mystery', 'Animation', 'Action', 'Action']
  - `user=1886`: NDCG=0.2038, div=1.0, nov=0.1141, genres=['Comedy', 'Action', 'Drama', 'Adventure', 'Documentary', 'Crime']

### `exp3b_rl_gdpo`
- **Shuffle Invariance (Top-6 Jaccard)**: `0.6645`
- **Potential Reward-Hacking Rate** (NDCG < 0.25 despite high diversity/novelty): `0.18` (18/100)
- **Sample Flagged Cases**:
  - `user=5566`: NDCG=0.1745, div=0.8333, nov=0.2484, genres=['Comedy', 'Animation', 'Thriller', 'Drama', 'Documentary', 'Comedy']
  - `user=4343`: NDCG=0.0, div=1.0, nov=0.0715, genres=['Western', "Children's", 'Mystery', 'Comedy', 'Animation', 'Horror']
  - `user=1886`: NDCG=0.0, div=0.8333, nov=0.2435, genres=['Comedy', 'Adventure', 'Documentary', 'Thriller', 'Crime', 'Comedy']
