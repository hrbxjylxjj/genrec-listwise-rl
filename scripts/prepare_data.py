#!/usr/bin/env python3
"""Prepare MovieLens-1M (or synthetic) ranking splits, train Pointwise Teacher, and run Exp 0 baselines."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from genrec.config import load_config, seed_everything
from genrec.data.movielens import build_ranking_samples
from genrec.data.teacher import train_and_score_teacher
from genrec.eval.metrics import evaluate_baselines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--dataset", type=str, default=None, help="Override data.dataset (movielens-1m | synthetic)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg.get("seed", 42)))

    dcfg = cfg["data"]
    dataset = args.dataset or dcfg["dataset"]
    list_len = int(dcfg["list_len"])
    eval_ks = cfg.get("eval", {}).get("ks", [3, list_len])

    print(f"[Prepare] Building ranking dataset: {dataset} ...")
    stats = build_ranking_samples(
        dataset=dataset,
        raw_dir=dcfg["raw_dir"],
        out_dir=dcfg["data_dir"],
        num_candidates=int(dcfg["num_candidates"]),
        list_len=list_len,
        max_history=int(dcfg["max_history"]),
        min_user_interactions=int(dcfg.get("min_user_interactions", 25)),
        max_train_samples=dcfg.get("max_train_samples"),
        max_val_samples=dcfg.get("max_val_samples"),
        max_test_samples=dcfg.get("max_test_samples"),
        seed=int(cfg.get("seed", 42)),
    )
    print(f"[Prepare] Dataset stats: {json.dumps(stats, indent=2)}")

    print("[Prepare] Training Pointwise Teacher & scoring all splits ...")
    t_stats = train_and_score_teacher(dcfg["data_dir"])
    print(f"[Prepare] Teacher trained: {t_stats}")

    print("[Prepare] Evaluating Exp 0a (Pointwise Teacher) & Exp 0b (Teacher + MMR) ...")
    baselines = evaluate_baselines(dcfg["data_dir"], split="test", list_len=list_len, ks=eval_ks)
    out_file = Path(dcfg["data_dir"]) / "baseline_metrics.json"
    out_file.write_text(json.dumps(baselines, indent=2), encoding="utf-8")
    print(json.dumps(baselines, indent=2))


if __name__ == "__main__":
    main()
