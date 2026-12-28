# Ablation Comparison Summary (v5.1: Strong HistGBDT Teacher + Relevance-Gated Multi-Objective RL)

| Experiment | NDCG@3 | NDCG@6 | HITRATE@6 | Genre Diversity | Streak Violation (↓) | Avg Streak (↓) | Long-Tail Novelty | Shuffle Invariance (↑) | Hack Rate (↓) | Latency (ms/req) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **exp0a_ridge_teacher** | 0.4381 | 0.4531 | 0.9020 | 0.5592 | 0.7810 | 1.629 | 0.0076 | — | — | — |
| **exp0b_gbdt_teacher** | 0.4868 | 0.5113 | 0.9340 | 0.5378 | 0.8080 | 1.715 | 0.0097 | — | — | — |
| **exp0c_gbdt_plus_mmr** | 0.4475 | 0.4505 | 0.9160 | 0.6997 | 0.0060 | 0.008 | 0.0107 | — | — | — |
| **exp1_sft_ntp** | **0.5476** | 0.5673 | 0.9510 | 0.4665 | 0.8770 | 2.282 | 0.0205 | 0.7574 | 0.0% | 40.34 |
| **exp2_sft_set_kl** | 0.5288 | 0.5572 | 0.9430 | 0.4803 | 0.8720 | 2.258 | 0.0172 | 0.7694 | 0.0% | 39.60 |
| **exp3a_rl_grpo** | 0.5413 | **0.5691** | **0.9540** | 0.4937 | 0.8510 | 2.091 | 0.0169 | 0.7726 | 0.0% | 39.96 |
| **exp3b_rl_gdpo** | 0.5424 | **0.5647** | 0.9490 | **0.5107** | **0.8440** | **1.963** | **0.0205** | **0.8084** | 0.0% | 39.69 |
