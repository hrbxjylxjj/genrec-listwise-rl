#!/usr/bin/env python3
"""Evaluate multiple checkpoints side-by-side and generate ablation & failure analysis reports."""

from __future__ import annotations

import argparse
from pathlib import Path

from genrec.config import get_device, load_config, seed_everything
from genrec.data.dataset import RankingDataset
from genrec.eval.failure_analysis import run_failure_analysis
from genrec.eval.metrics import evaluate_baselines
from genrec.model.wrapper import load_genrec_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument(
        "--checkpoints",
        nargs="+",
        required=True,
        help="List of name=path pairs, e.g. exp1_sft_ntp=outputs/exp1_sft_ntp/best",
    )
    parser.add_argument("--output_dir", type=str, default="outputs/final_report")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg.get("seed", 42)))
    device = get_device()
    dcfg = cfg["data"]
    data_dir = Path(dcfg["data_dir"])
    list_len = int(dcfg["list_len"])
    eval_ks = cfg.get("eval", {}).get("ks", [3, list_len])

    baselines = evaluate_baselines(data_dir, split="test", list_len=list_len, ks=eval_ks)
    bundles = {}
    first_tokenizer = None
    for spec in args.checkpoints:
        name, ckpt_path = spec.split("=", 1)
        print(f"[Eval] Loading {name} from {ckpt_path} ...")
        b = load_genrec_checkpoint(cfg, ckpt_path, device=device, trainable=False)
        bundles[name] = b
        if first_tokenizer is None:
            first_tokenizer = b.tokenizer

    test_ds = RankingDataset(
        jsonl_path=data_dir / "test.jsonl",
        items_path=data_dir / "items.json",
        tokenizer=first_tokenizer,
        num_candidates=int(dcfg["num_candidates"]),
        list_len=list_len,
        max_prompt_tokens=int(cfg["model"].get("max_prompt_tokens", 1024)),
        shuffle_candidates=False,
        seed=int(cfg.get("seed", 42)),
    )

    run_failure_analysis(
        model_bundles=bundles,
        baseline_metrics=baselines,
        test_dataset=test_ds,
        list_len=list_len,
        output_dir=args.output_dir,
        shuffle_samples=int(cfg.get("eval", {}).get("shuffle_invariance_samples", 100)),
    )
    print(f"[Eval] Report saved to {args.output_dir}/summary_table.md and {args.output_dir}/failure_analysis.md")


if __name__ == "__main__":
    main()
