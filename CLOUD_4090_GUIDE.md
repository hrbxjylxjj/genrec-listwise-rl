# Single RTX 4090 Cloud Runbook (AutoDL / RunPod / Vast.ai)

This guide gets you from a blank cloud GPU instance to a complete 4-experiment ablation table + failure analysis report in **~2–3.5 GPU hours** (~¥10–25 on AutoDL or ~$1.5–$2.5 on RunPod).

---

## 1. Recommended Instance Spec
- **GPU**: 1× RTX 4090 (24 GB VRAM) — `bf16` native support
- **Image**: PyTorch 2.4+ / CUDA 12.1+ / Python 3.10+
- **Disk**: ≥ 30 GB (for MovieLens-1M + Qwen2.5-0.5B weights + 4 checkpoints)

## 2. Environment Setup (5 min)

```bash
# 1. Clone or upload this repo to the cloud instance
cd ~/genrec-listwise-rl

# 2. (China Mainland AutoDL users) enable HF mirror for fast Qwen download
export HF_ENDPOINT=https://hf-mirror.com

# 3. Install dependencies
pip install -r requirements.txt
pip install -e .

# 4. Run 20-second sanity test first!
pytest -v && python scripts/smoke_test.py
```

## 3. Run Experiments Inside `tmux` (Disconnect-Safe)

```bash
tmux new -s genrec

# Step 0: Auto-download MovieLens-1M, build train/val/test, train Pointwise Teacher & MMR baseline (~1 min)
python scripts/prepare_data.py --config configs/base.yaml

# Step 1: Exp 1 — Pure NTP SFT (~20-30 min on 4090)
python scripts/train_sft.py --config configs/sft_ntp.yaml

# Step 2: Exp 2 — NTP + Set Loss + Teacher Rank-KL SFT (~20-30 min on 4090)
python scripts/train_sft.py --config configs/sft_set_kl.yaml

# Step 3a: Exp 3a — Multi-Objective Scalarized GRPO (~35-45 min on 4090)
python scripts/train_rl.py --config configs/rl_grpo.yaml

# Step 3b: Exp 3b — Multi-Objective Decoupled GDPO (~35-45 min on 4090)
python scripts/train_rl.py --config configs/rl_gdpo.yaml

# Step 4: Full Evaluation + Failure Analysis Report (~3 min)
python scripts/evaluate.py --config configs/base.yaml \
  --checkpoints \
    exp1_sft_ntp=outputs/exp1_sft_ntp/best \
    exp2_sft_set_kl=outputs/exp2_sft_set_kl/best \
    exp3a_rl_grpo=outputs/exp3a_rl_grpo/best \
    exp3b_rl_gdpo=outputs/exp3b_rl_gdpo/best \
  --output_dir outputs/final_report
```

Or run the entire sequence with a single script:
```bash
bash scripts/run_ablations.sh
```

## 4. What to Download Back to Your Laptop Before Destroying the Instance
1. `outputs/final_report/summary_table.md` & `outputs/final_report/failure_analysis.md`
2. `outputs/*/metrics.jsonl` (for plotting SFT loss curves, RL reward/entropy/novelty curves)
3. Update the Experiment Matrix in `README.md` with your real numbers & push to your public GitHub!

## 5. VRAM & Speed Troubleshooting
- **OOM on 24GB?** Reduce `rl.batch_size: 2` and raise `rl.grad_accum_steps: 4` (keeps effective batch size identical).
- **Want to try `Qwen/Qwen3-0.6B`?** Just edit `model.model_name: "Qwen/Qwen3-0.6B"` in `configs/base.yaml`.
- **Want even faster iteration (~30 min total for all 4 experiments)?** Set `data.max_train_samples: 3000`, `sft.epochs: 1`, `rl.max_steps: 150`.
