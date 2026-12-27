#!/usr/bin/env python3
"""Zero-GPU, zero-download end-to-end CPU smoke test.

Exercises EVERY component of the repo in ~15 seconds on CPU:
1. Synthetic ranking dataset (train-only popularity/novelty) + Pointwise Teacher + MMR baseline
2. Tiny 2-layer Qwen2 model with <CAND_00>..<CAND_11> index tokens & memory-safe K-step lm_head forward
3. Exp 1 (Pure NTP SFT) & Exp 2 (NTP + Set Loss + Teacher Rank-KL SFT, genuine-positive masked)
4. Exp 3a (Scalarized GRPO) & Exp 3b (Decoupled GDPO) with multi-epoch PPO & constrained rollouts
5. Automated evaluation + shuffle-invariance + reward-hacking failure analysis report
"""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import torch

from genrec.config import seed_everything
from genrec.data.dataset import RankingDataset
from genrec.data.movielens import build_ranking_samples
from genrec.data.teacher import train_and_score_teacher
from genrec.eval.failure_analysis import run_failure_analysis
from genrec.eval.metrics import evaluate_baselines
from genrec.model.wrapper import build_tiny_smoke_model, load_genrec_checkpoint
from genrec.trainers.grpo_trainer import run_rl_training
from genrec.trainers.sft_trainer import run_sft_training


def main() -> None:
    seed_everything(42)
    device = torch.device("cpu")
    num_candidates = 12
    list_len = 4

    with tempfile.TemporaryDirectory(prefix="genrec_smoke_") as tmp:
        root = Path(tmp)
        data_dir = root / "data"
        out_dir = root / "outputs"

        print("[Smoke 1/5] Generating synthetic dataset + Pointwise Teacher + MMR ...")
        stats = build_ranking_samples(
            dataset="synthetic",
            raw_dir=root / "raw",
            out_dir=data_dir,
            num_candidates=num_candidates,
            list_len=list_len,
            max_history=6,
            min_user_interactions=18,
            max_train_samples=32,
            max_val_samples=12,
            max_test_samples=12,
            seed=42,
        )
        train_and_score_teacher(data_dir)
        baselines = evaluate_baselines(data_dir, split="test", list_len=list_len, ks=[2, list_len])
        print(f"  Data stats: {stats}")
        print(f"  Exp 0a Ridge   NDCG@{list_len}: {baselines['exp0a_ridge_teacher'][f'ndcg@{list_len}']}")
        print(f"  Exp 0b GBDT    NDCG@{list_len}: {baselines['exp0b_gbdt_teacher'][f'ndcg@{list_len}']}")
        print(f"  Exp 0c MMR     NDCG@{list_len}: {baselines['exp0c_gbdt_plus_mmr'][f'ndcg@{list_len}']} | Streak: {baselines['exp0c_gbdt_plus_mmr']['streak_violation_rate']}")

        base_cfg = {
            "seed": 42,
            "data": {"num_candidates": num_candidates, "list_len": list_len},
            "model": {"max_prompt_tokens": 512},
            "eval": {"ks": [2, list_len]},
            "sft": {
                "epochs": 1,
                "batch_size": 4,
                "grad_accum_steps": 1,
                "learning_rate": 1e-3,
                "embedding_lr": 2e-3,
                "weight_decay": 0.0,
                "warmup_ratio": 0.1,
                "max_grad_norm": 1.0,
                "log_every": 4,
                "eval_every": 0,
            },
            "rl": {
                "max_steps": 3,
                "batch_size": 2,
                "group_size": 4,
                "ppo_epochs": 2,
                "micro_rollout_bsz": 4,
                "learning_rate": 5e-4,
                "max_grad_norm": 1.0,
                "temperature": 1.0,
                "clip_low": 0.2,
                "clip_high": 0.28,
                "kl_coef": 0.04,
                "entropy_coef": 0.005,
                "dynamic_sampling": True,
                "log_every": 1,
                "eval_every": 0,
                "reward_weights": {"relevance": 0.55, "diversity": 0.30, "novelty": 0.15},
                "streak_penalty": 0.25,
            },
        }

        def make_ds(split: str, tokenizer, shuffle: bool) -> RankingDataset:
            return RankingDataset(
                jsonl_path=data_dir / f"{split}.jsonl",
                items_path=data_dir / "items.json",
                tokenizer=tokenizer,
                num_candidates=num_candidates,
                list_len=list_len,
                max_prompt_tokens=512,
                shuffle_candidates=shuffle,
                seed=42,
            )

        print("[Smoke 2/5] Running Exp 1 (SFT-NTP) & Exp 2 (SFT-Set+KL) ...")
        b_ntp = build_tiny_smoke_model(num_candidates=num_candidates, device=device)
        cfg1 = copy.deepcopy(base_cfg)
        cfg1["exp_name"] = "exp1_sft_ntp"
        cfg1["sft"].update({"w_ntp": 1.0, "w_set": 0.0, "w_rank_kl": 0.0})
        run_sft_training(cfg1, b_ntp, make_ds("train", b_ntp.tokenizer, True), make_ds("val", b_ntp.tokenizer, False), out_dir / "exp1")

        b_set = build_tiny_smoke_model(num_candidates=num_candidates, device=device)
        cfg2 = copy.deepcopy(base_cfg)
        cfg2["exp_name"] = "exp2_sft_set_kl"
        cfg2["sft"].update({"w_ntp": 0.5, "w_set": 0.5, "w_rank_kl": 0.2})
        run_sft_training(cfg2, b_set, make_ds("train", b_set.tokenizer, True), make_ds("val", b_set.tokenizer, False), out_dir / "exp2")

        print("[Smoke 3/5] Running Exp 3a (RL-GRPO, ppo_epochs=2) from Exp 2 checkpoint ...")
        cfg3a = copy.deepcopy(base_cfg)
        cfg3a["rl"]["algorithm"] = "grpo"
        pol_grpo = load_genrec_checkpoint(cfg3a, out_dir / "exp2/best", device=device, trainable=True)
        ref_grpo = load_genrec_checkpoint(cfg3a, out_dir / "exp2/best", device=device, trainable=False)
        res_grpo = run_rl_training(cfg3a, pol_grpo, ref_grpo, make_ds("train", pol_grpo.tokenizer, True), make_ds("val", pol_grpo.tokenizer, False), out_dir / "exp3a")
        assert "val_reward_total" in res_grpo["final_val"]

        print("[Smoke 4/5] Running Exp 3b (RL-GDPO, ppo_epochs=2) from Exp 2 checkpoint ...")
        cfg3b = copy.deepcopy(base_cfg)
        cfg3b["rl"]["algorithm"] = "gdpo"
        pol_gdpo = load_genrec_checkpoint(cfg3b, out_dir / "exp2/best", device=device, trainable=True)
        ref_gdpo = load_genrec_checkpoint(cfg3b, out_dir / "exp2/best", device=device, trainable=False)
        res_gdpo = run_rl_training(cfg3b, pol_gdpo, ref_gdpo, make_ds("train", pol_gdpo.tokenizer, True), make_ds("val", pol_gdpo.tokenizer, False), out_dir / "exp3b")
        assert "val_reward_total" in res_gdpo["final_val"]

        print("[Smoke 5/5] Running Full Evaluation & Failure Analysis Report ...")
        test_ds = make_ds("test", pol_gdpo.tokenizer, False)
        report = run_failure_analysis(
            model_bundles={
                "exp1_sft_ntp": b_ntp,
                "exp2_sft_set_kl": b_set,
                "exp3a_rl_grpo": pol_grpo,
                "exp3b_rl_gdpo": pol_gdpo,
            },
            baseline_metrics=baselines,
            test_dataset=test_ds,
            list_len=list_len,
            output_dir=out_dir / "report",
            shuffle_samples=8,
        )
        assert (out_dir / "report/summary_table.md").exists()
        assert (out_dir / "report/failure_analysis.md").exists()
        for name, m in report["metrics"].items():
            assert m["duplicate_item_rate"] == 0.0, f"Duplicate item generated in {name}!"

        print("\n" + (out_dir / "report/summary_table.md").read_text(encoding="utf-8"))
        print("[SUCCESS] Full end-to-end CPU smoke test passed with 0 errors and 0 duplicate items!")


if __name__ == "__main__":
    main()
