#!/usr/bin/env python3
"""Run Stage 2 Multi-Objective Listwise RL (Exp 3a: GRPO or Exp 3b: Decoupled GDPO)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from genrec.config import get_device, load_config, seed_everything
from genrec.data.dataset import RankingDataset
from genrec.model.wrapper import load_genrec_checkpoint
from genrec.trainers.grpo_trainer import run_rl_training


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(int(cfg.get("seed", 42)))
    device = get_device()
    init_ckpt = cfg["init_checkpoint"]
    print(f"[RL] exp={cfg.get('exp_name')} algo={cfg['rl']['algorithm']} init={init_ckpt} device={device}")

    policy_bundle = load_genrec_checkpoint(cfg, init_ckpt, device=device, trainable=True)
    ref_bundle = load_genrec_checkpoint(cfg, init_ckpt, device=device, trainable=False)

    dcfg = cfg["data"]
    data_dir = Path(dcfg["data_dir"])
    train_ds = RankingDataset(
        jsonl_path=data_dir / "train.jsonl",
        items_path=data_dir / "items.json",
        tokenizer=policy_bundle.tokenizer,
        num_candidates=int(dcfg["num_candidates"]),
        list_len=int(dcfg["list_len"]),
        max_prompt_tokens=int(cfg["model"].get("max_prompt_tokens", 1024)),
        shuffle_candidates=bool(dcfg.get("shuffle_candidates", True)),
        seed=int(cfg.get("seed", 42)),
    )
    val_ds = RankingDataset(
        jsonl_path=data_dir / "val.jsonl",
        items_path=data_dir / "items.json",
        tokenizer=policy_bundle.tokenizer,
        num_candidates=int(dcfg["num_candidates"]),
        list_len=int(dcfg["list_len"]),
        max_prompt_tokens=int(cfg["model"].get("max_prompt_tokens", 1024)),
        shuffle_candidates=False,
        seed=int(cfg.get("seed", 42)),
    )

    res = run_rl_training(cfg, policy_bundle, ref_bundle, train_ds, val_ds, output_dir=cfg["output_dir"])
    print("[RL] Done:", json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
