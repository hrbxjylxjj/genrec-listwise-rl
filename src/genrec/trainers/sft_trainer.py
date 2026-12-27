"""Stage 1 监督微调（SFT）训练器：支持纯 NTP 与「NTP + Set Loss + Teacher Rank-KL」对比。

【SFT 和后面 Stage 2（RL）是什么关系？】
- 如果直接从没学过排序的 Qwen 底座开 RL，模型随机乱排的 8 条列表全是垃圾，RL 根本探索不出正向信号；
- Stage 1 SFT 相当于先让模型“模仿历史高分正样本 + 学习精排老师的全候选池打分排序”，
  快速具备不错的相关性底盘，再把最优 SFT Checkpoint 交给 Stage 2 RL 去优化 Listwise 多样性与长尾新颖度！
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from genrec.data.dataset import RankingDataset, collate_sft_batch
from genrec.eval.metrics import evaluate_model_on_dataset
from genrec.model.losses import compute_sft_losses
from genrec.model.wrapper import (
    GenRecModelBundle,
    forward_candidate_step_logits,
    save_genrec_checkpoint,
)


def _build_optimizer(model: torch.nn.Module, base_lr: float, emb_lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """差异化学习率：给新扩充的 <CAND_i> 词表嵌入层（embed_tokens/lm_head）设更高学习率，收敛更快。"""
    emb_params, other_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "embed_tokens" in name or "lm_head" in name:
            emb_params.append(p)
        else:
            other_params.append(p)
    groups = []
    if other_params:
        groups.append({"params": other_params, "lr": base_lr, "weight_decay": weight_decay})
    if emb_params:
        groups.append({"params": emb_params, "lr": emb_lr, "weight_decay": 0.0})
    return torch.optim.AdamW(groups)


def _cosine_lr_multiplier(step: int, warmup_steps: int, total_steps: int) -> float:
    """线性 Warmup + 余弦退火学习率调度（最低衰减到初始 LR 的 10%）。"""
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def run_sft_training(
    cfg: Dict[str, Any],
    bundle: GenRecModelBundle,
    train_dataset: RankingDataset,
    val_dataset: RankingDataset,
    output_dir: str | Path,
) -> Dict[str, Any]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    log_file = out_path / "metrics.jsonl"

    sft_cfg = cfg["sft"]
    epochs = int(sft_cfg.get("epochs", 2))
    batch_size = int(sft_cfg.get("batch_size", 4))
    grad_accum = int(sft_cfg.get("grad_accum_steps", 4))
    max_grad_norm = float(sft_cfg.get("max_grad_norm", 1.0))
    log_every = int(sft_cfg.get("log_every", 25))
    eval_every = int(sft_cfg.get("eval_every", 200))
    list_len = int(cfg["data"]["list_len"])
    eval_ks = cfg.get("eval", {}).get("ks", [3, list_len])

    loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_sft_batch(b, bundle.tokenizer.pad_token_id),
    )

    optimizer = _build_optimizer(
        bundle.model,
        base_lr=float(sft_cfg.get("learning_rate", 2e-4)),
        emb_lr=float(sft_cfg.get("embedding_lr", 5e-4)),
        weight_decay=float(sft_cfg.get("weight_decay", 0.01)),
    )

    total_opt_steps = max(1, (len(loader) * epochs + grad_accum - 1) // grad_accum)
    warmup_steps = int(total_opt_steps * float(sft_cfg.get("warmup_ratio", 0.05)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: _cosine_lr_multiplier(s, warmup_steps, total_opt_steps)
    )

    best_ndcg = -1.0
    global_step = 0
    micro_step = 0
    running: Dict[str, float] = {"loss": 0.0, "loss_ntp": 0.0, "loss_set": 0.0, "loss_rank_kl": 0.0}
    running_cnt = 0

    bundle.model.train()
    optimizer.zero_grad()

    for epoch in range(epochs):
        pbar = tqdm(loader, desc=f"SFT[{cfg.get('exp_name', 'sft')}] Epoch {epoch+1}/{epochs}", leave=False)
        for batch in pbar:
            micro_step += 1
            input_ids = batch["input_ids"].to(bundle.device)
            attention_mask = batch["attention_mask"].to(bundle.device)
            target_slots = batch["target_slots"].to(bundle.device)
            teacher_scores = batch["teacher_scores"].to(bundle.device)
            num_positives = batch["num_positives"].to(bundle.device)

            # 省显存前向：只算 K 个决策位置对 M 个候选槽位的打分 [B, K, M]
            cand_logits = forward_candidate_step_logits(
                bundle=bundle,
                input_ids=input_ids,
                attention_mask=attention_mask,
                prompt_len=batch["prompt_len"],
                list_len=list_len,
                target_slots=target_slots,
                mask_already_picked=True,
            )
            # Exp 1 纯 NTP 时 w_set=0, w_rank_kl=0；Exp 2 开启三元联合优化
            loss, m = compute_sft_losses(
                cand_logits=cand_logits,
                target_slots=target_slots,
                teacher_scores=teacher_scores,
                num_positives=num_positives,
                w_ntp=float(sft_cfg.get("w_ntp", 1.0)),
                w_set=float(sft_cfg.get("w_set", 0.0)),
                w_rank_kl=float(sft_cfg.get("w_rank_kl", 0.0)),
                kl_temperature=float(sft_cfg.get("kl_temperature", 1.0)),
            )

            # 梯度累积：小 Batch 攒够 grad_accum 次再更新一次参数，等效大 Batch 更稳
            (loss / grad_accum).backward()
            for k in running:
                running[k] += m[k]
            running_cnt += 1

            if micro_step % grad_accum == 0 or micro_step == len(loader) * (epoch + 1):
                torch.nn.utils.clip_grad_norm_(bundle.model.parameters(), max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % log_every == 0 or global_step == 1:
                    avg = {k: round(v / max(running_cnt, 1), 5) for k, v in running.items()}
                    record = {"stage": "sft_train", "step": global_step, "epoch": epoch + 1, **avg}
                    with log_file.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(record) + "\n")
                    pbar.set_postfix(loss=f"{avg['loss']:.3f}", set=f"{avg['loss_set']:.3f}", kl=f"{avg['loss_rank_kl']:.3f}")
                    running = {k: 0.0 for k in running}
                    running_cnt = 0

                if eval_every > 0 and global_step % eval_every == 0:
                    val_metrics = evaluate_model_on_dataset(bundle, val_dataset, list_len=list_len, ks=eval_ks)
                    val_record = {"stage": "sft_val", "step": global_step, **val_metrics}
                    with log_file.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(val_record) + "\n")
                    key_metric = val_metrics.get(f"ndcg@{list_len}", 0.0)
                    if key_metric > best_ndcg:
                        best_ndcg = key_metric
                        save_genrec_checkpoint(bundle, out_path / "best", extra_meta={"val_metrics": val_metrics})
                    bundle.model.train()

    final_val = evaluate_model_on_dataset(bundle, val_dataset, list_len=list_len, ks=eval_ks)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"stage": "sft_val_final", "step": global_step, **final_val}) + "\n")

    key_metric = final_val.get(f"ndcg@{list_len}", 0.0)
    if key_metric >= best_ndcg or not (out_path / "best").exists():
        best_ndcg = key_metric
        save_genrec_checkpoint(bundle, out_path / "best", extra_meta={"val_metrics": final_val})
    save_genrec_checkpoint(bundle, out_path / "last", extra_meta={"val_metrics": final_val})

    return {"best_val_ndcg": best_ndcg, "final_val": final_val, "steps": global_step}
