#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

echo "=== [Step 0] Preparing MovieLens-1M + Pointwise Teacher & MMR Baselines ==="
python scripts/prepare_data.py --config configs/base.yaml

echo "=== [Step 1] Exp 1: Pure NTP SFT ==="
python scripts/train_sft.py --config configs/sft_ntp.yaml

echo "=== [Step 2] Exp 2: Unified Rank-Rerank SFT (NTP + Set Loss + Teacher Rank-KL) ==="
python scripts/train_sft.py --config configs/sft_set_kl.yaml

echo "=== [Step 3a] Exp 3a: Multi-Objective Listwise RL (Naive GRPO) ==="
python scripts/train_rl.py --config configs/rl_grpo.yaml

echo "=== [Step 3b] Exp 3b: Multi-Objective Listwise RL (Decoupled GDPO) ==="
python scripts/train_rl.py --config configs/rl_gdpo.yaml

echo "=== [Step 4] Generating Final Comparison Table & Failure Analysis Report ==="
python scripts/evaluate.py --config configs/base.yaml \
  --checkpoints \
    exp1_sft_ntp=outputs/exp1_sft_ntp/best \
    exp2_sft_set_kl=outputs/exp2_sft_set_kl/best \
    exp3a_rl_grpo=outputs/exp3a_rl_grpo/best \
    exp3b_rl_gdpo=outputs/exp3b_rl_gdpo/best \
  --output_dir outputs/final_report

echo "=== All ablations completed! Check outputs/final_report/summary_table.md ==="
