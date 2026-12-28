"""Stage 2 多目标 Listwise 强化学习训练器（支持标准 GRPO 与解耦 GDPO 对比）。

【零 RL 基础：把整个训练循环翻译成你熟悉的“推荐混排语言”】
- policy_bundle（策略模型 Actor）= 正在被训练的“神经网络生成器”，吃进用户历史+30个候选，吐出有序 Top-6 列表。
- ref_bundle（参考模型 Ref）     = 冻结参数不动、刚做完 SFT 的老模型，用来计算 KL 散度当“拴狗绳”，防 RL 学歪。
- reward_engine（奖励裁判）      = 看完整条 Top-6 列表后，从“相关性、打散多样性、长尾新颖度”三个维度打分。

每 1 个训练 Step 做的 6 件事：
1. 取 B=4 个用户请求，每个请求复制 G=8 份 -> 凑成 32 条输入；
2. 【Rollout 试排】用当前策略按温度 T=0.9 随机试排出 8 种不同且无重复的列表，并记下当初每步的概率 old_log_probs；
3. 【裁判打分】用 ListwiseRewardEngine 给这 32 条列表逐一打出 (相关性, 多样性, 新颖度) 三个分；
4. 【算相对优势】在每个用户的 8 条列表内部做标准化（GRPO 或 GDPO），挑出好排法（A>0）和差排法（A<0）；
5. 【算参考概率】让冻结的 SFT 老模型也对这批列表算一次概率 ref_log_probs（用于后续算 KL 防跑偏）；
6. 【多轮 PPO 更新】用这同一批试排结果跑 ppo_epochs=2 轮梯度更新：
   - 第 1 轮：新旧模型一样（ratio = 1.0），按优势方向迈出第一步；
   - 第 2 轮：模型已经变了（ratio != 1.0），如果某步概率拉得太猛超过 [0.8, 1.28]，Clip-Higher 自动刹车！
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from tqdm import tqdm

from genrec.data.dataset import RankingDataset
from genrec.eval.metrics import evaluate_model_on_dataset
from genrec.model.losses import compute_rl_policy_loss
from genrec.model.wrapper import (
    GenRecModelBundle,
    constrained_rollout,
    forward_candidate_step_logits,
    save_genrec_checkpoint,
)
from genrec.rl.advantage import compute_group_advantages
from genrec.rl.rewards import ListwiseRewardEngine


def _pad_prompts(prompts: List[List[int]], pad_token_id: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """对不同长度的 Prompt 做左填充（Left Padding），保证所有样本的最后一个有效 Token 对齐在最右侧。"""
    max_p = max(len(p) for p in prompts)
    ids, masks = [], []
    for p in prompts:
        pad = max_p - len(p)
        ids.append([pad_token_id] * pad + p)
        masks.append([0] * pad + [1] * len(p))
    return torch.tensor(ids, dtype=torch.long, device=device), torch.tensor(masks, dtype=torch.long, device=device)


def _compute_sequence_log_probs(
    bundle: GenRecModelBundle,
    prompt_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    chosen_slots: torch.Tensor,
    temperature: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """给定已经采样好的列表 chosen_slots，一次前向算出模型在每一步的对数概率 [N, K] 和熵 [N, K]。

    注意：这里必须除以与采样时完全相同的 `temperature`，且施加完全相同的“已选 Mask”，
    才能保证第 1 轮 PPO 更新前 `new_log_probs == old_log_probs`（即重要性采样比 ratio 精确等于 1.0）！
    """
    device = prompt_ids.device
    cand_ids_t = torch.tensor(bundle.cand_token_ids, dtype=torch.long, device=device)
    chosen_token_ids = cand_ids_t[chosen_slots]  # 把槽位下标 0..M-1 转成词表里的 <CAND_i> token ID
    list_len = chosen_slots.size(1)
    prompt_len = prompt_ids.size(1)

    full_ids = torch.cat([prompt_ids, chosen_token_ids], dim=1)
    full_mask = torch.cat(
        [prompt_mask, torch.ones((prompt_ids.size(0), list_len), dtype=prompt_mask.dtype, device=device)],
        dim=1,
    )

    # 省显存前向：只对最后 K 个决策位乘 lm_head，避免 24GB 4090 OOM
    cand_logits = forward_candidate_step_logits(
        bundle=bundle,
        input_ids=full_ids,
        attention_mask=full_mask,
        prompt_len=prompt_len,
        list_len=list_len,
        target_slots=chosen_slots,
        mask_already_picked=True,
    )  # [N, K, M]

    scaled = cand_logits / max(temperature, 1e-4)
    log_probs_all = F.log_softmax(scaled, dim=-1)
    probs_all = log_probs_all.exp()

    # 取出实际被选中的那个候选槽位对应的对数概率 log pi(a_t | s, a_{<t})
    chosen_lp = log_probs_all.gather(dim=-1, index=chosen_slots.unsqueeze(-1)).squeeze(-1)  # [N, K]
    # 信息熵 H = -sum p * log(p)，用来监控策略是否过早塌缩成死板的确定性输出
    step_ent = -(probs_all * log_probs_all.clamp(min=-30.0)).sum(dim=-1)  # [N, K]
    return chosen_lp, step_ent


@torch.no_grad()
def _chunked_rollout(
    bundle: GenRecModelBundle,
    prompt_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    list_len: int,
    group_size: int,
    temperature: float,
    chunk_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """利用 Prefix KV-Cache Sharing 按去重 Prompt 分块执行 Rollout（Prefill 算力直降 G 倍！）。"""
    all_slots, all_lps = [], []
    n_prompts = prompt_ids.size(0)
    prompt_chunk = max(1, chunk_size // max(group_size, 1))
    for s in range(0, n_prompts, prompt_chunk):
        slots, lps, _ = constrained_rollout(
            bundle=bundle,
            prompt_ids=prompt_ids[s : s + prompt_chunk],
            attention_mask=prompt_mask[s : s + prompt_chunk],
            list_len=list_len,
            temperature=temperature,
            greedy=False,
            group_size=group_size,
        )
        all_slots.append(slots)
        all_lps.append(lps)
    return torch.cat(all_slots, dim=0), torch.cat(all_lps, dim=0)


@torch.no_grad()
def _chunked_ref_log_probs(
    ref_bundle: GenRecModelBundle,
    rep_ids: torch.Tensor,
    rep_mask: torch.Tensor,
    chosen_slots: torch.Tensor,
    temperature: float,
    chunk_size: int,
) -> torch.Tensor:
    """分批计算冻结 SFT 参考模型的对数概率（不需要梯度，仅作 KL 散度基线）。"""
    all_ref = []
    n = rep_ids.size(0)
    for s in range(0, n, chunk_size):
        ref_lp, _ = _compute_sequence_log_probs(
            ref_bundle,
            rep_ids[s : s + chunk_size],
            rep_mask[s : s + chunk_size],
            chosen_slots[s : s + chunk_size],
            temperature=temperature,
        )
        all_ref.append(ref_lp)
    return torch.cat(all_ref, dim=0)


def run_rl_training(
    cfg: Dict[str, Any],
    policy_bundle: GenRecModelBundle,
    ref_bundle: GenRecModelBundle,
    train_dataset: RankingDataset,
    val_dataset: RankingDataset,
    output_dir: str | Path,
) -> Dict[str, Any]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    log_file = out_path / "metrics.jsonl"

    rl_cfg = cfg["rl"]
    algorithm = str(rl_cfg.get("algorithm", "gdpo"))
    max_steps = int(rl_cfg.get("max_steps", 300))
    batch_size = int(rl_cfg.get("batch_size", 4))
    group_size = int(rl_cfg.get("group_size", 8))
    ppo_epochs = int(rl_cfg.get("ppo_epochs", 2))
    micro_rollout_bsz = int(rl_cfg.get("micro_rollout_bsz", 8))
    temperature = float(rl_cfg.get("temperature", 0.9))
    max_grad_norm = float(rl_cfg.get("max_grad_norm", 1.0))
    log_every = int(rl_cfg.get("log_every", 10))
    eval_every = int(rl_cfg.get("eval_every", 50))
    list_len = int(cfg["data"]["list_len"])
    eval_ks = cfg.get("eval", {}).get("ks", [3, list_len])

    reward_weights = dict(rl_cfg["reward_weights"])
    reward_engine = ListwiseRewardEngine(
        items=train_dataset.items,
        weights=reward_weights,
        streak_penalty=float(rl_cfg.get("streak_penalty", 0.25)),
    )

    # RL 微调学习率通常比 SFT 小一个数量级，配合温和余弦退火（最低 20%）稳定后段收敛
    trainable_params = [p for p in policy_bundle.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=float(rl_cfg.get("learning_rate", 5e-5)), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: 0.2 + 0.8 * 0.5 * (1.0 + math.cos(math.pi * min(float(s) / float(max(max_steps, 1)), 1.0))),
    )

    # 彻底冻结参考模型（SFT 初始权重），只做推理算 KL 锚点
    ref_bundle.model.eval()
    for p in ref_bundle.model.parameters():
        p.requires_grad_(False)

    # 先测一步初始 SFT 验证集 NDCG，作为 Guardrail 护栏基准（防选优把 Reward Hacking 崩盘点当 best！）
    ndcg_guardrail_ratio = float(rl_cfg.get("ndcg_guardrail_ratio", 0.92))
    init_val = evaluate_model_on_dataset(
        policy_bundle, val_dataset, list_len=list_len, ks=eval_ks, reward_engine=reward_engine
    )
    init_ndcg = float(init_val.get(f"ndcg@{list_len}", 0.0))
    ndcg_floor = init_ndcg * ndcg_guardrail_ratio
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"stage": "rl_val_init", "algorithm": algorithm, "step": 0, "ndcg_floor": round(ndcg_floor, 4), **init_val}) + "\n")
    policy_bundle.model.train()

    best_score = float(init_val["val_reward_total"])
    save_genrec_checkpoint(policy_bundle, out_path / "best", extra_meta={"val_metrics": init_val})
    n_train = len(train_dataset)
    rng = random.Random(int(cfg.get("seed", 42)))
    order = list(range(n_train))
    rng.shuffle(order)
    cursor = 0
    pbar = tqdm(range(1, max_steps + 1), desc=f"RL[{algorithm.upper()}]", leave=False)

    for step in pbar:
        if cursor + batch_size > n_train:
            rng.shuffle(order)
            cursor = 0
        batch_indices = [order[(cursor + i) % n_train] for i in range(batch_size)]
        cursor += batch_size
        samples = [train_dataset[idx] for idx in batch_indices]

        prompt_ids, prompt_mask = _pad_prompts(
            [s["prompt_ids"] for s in samples],
            pad_token_id=policy_bundle.tokenizer.pad_token_id,
            device=policy_bundle.device,
        )
        # === 第 1 步：Prefix KV-Cache 共享 Rollout（仅对 B 条 Prompt 做 1 次 Prefill，再共享 KV 采样 G 条列表！）===
        chosen_slots, old_log_probs = _chunked_rollout(
            bundle=policy_bundle,
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
            list_len=list_len,
            group_size=group_size,
            temperature=temperature,
            chunk_size=micro_rollout_bsz,
        )
        rep_ids = prompt_ids.repeat_interleave(group_size, dim=0)
        rep_mask = prompt_mask.repeat_interleave(group_size, dim=0)

        # === 第 2 步：多目标 Listwise 裁判打分 ===
        r_rel = torch.zeros((batch_size, group_size), dtype=torch.float32, device=policy_bundle.device)
        r_div = torch.zeros((batch_size, group_size), dtype=torch.float32, device=policy_bundle.device)
        r_nov = torch.zeros((batch_size, group_size), dtype=torch.float32, device=policy_bundle.device)
        streaks = []

        slots_cpu = chosen_slots.view(batch_size, group_size, list_len).cpu().tolist()
        for b_idx, sample in enumerate(samples):
            for g_idx in range(group_size):
                rb = reward_engine.score_list(sample["candidates"], sample["relevances"], slots_cpu[b_idx][g_idx])
                r_rel[b_idx, g_idx] = rb.relevance
                r_div[b_idx, g_idx] = rb.diversity
                r_nov[b_idx, g_idx] = rb.novelty
                streaks.append(1.0 if rb.streak_count > 0 else 0.0)

        # === 第 3 步：计算组内相对优势（GRPO vs GDPO）+ 过滤零方差无效组 ===
        advantages, active_mask = compute_group_advantages(
            reward_dict={"relevance": r_rel, "diversity": r_div, "novelty": r_nov},
            weights=reward_weights,
            algorithm=algorithm,
            dynamic_sampling=bool(rl_cfg.get("dynamic_sampling", True)),
        )
        active_frac = float(active_mask.mean().item())

        # 只保留有效请求组对应的 Rollout 参与反传，跳过全一样无区分度的样本
        flat_active = active_mask.repeat_interleave(group_size) > 0.5
        step_metrics: Dict[str, float] = {
            "rl_loss": 0.0,
            "pg_loss": 0.0,
            "kl_div": 0.0,
            "entropy": 0.0,
            "clip_frac": 0.0,
        }

        if active_frac > 0.0:
            act_ids = rep_ids[flat_active]
            act_mask = rep_mask[flat_active]
            act_slots = chosen_slots[flat_active]
            act_old_lp = old_log_probs[flat_active].detach()
            act_adv = advantages.reshape(-1)[flat_active].detach()

            # === 第 4 步：算一次冻结 SFT 老模型的对数概率（供下面多轮 PPO 复用算 KL）===
            act_ref_lp = _chunked_ref_log_probs(
                ref_bundle, act_ids, act_mask, act_slots, temperature=temperature, chunk_size=micro_rollout_bsz
            )

            # === 第 5 步：多轮 PPO 内部更新（ppo_epochs=2）===
            # 为什么循环 ppo_epochs 次？
            # - 如果只跑 1 次，new_lp == old_lp，ratio 恒为 1.0，PPO 的 Clip-Higher 根本不会触发；
            # - 跑 2 次后，第 2 次计算出的 new_lp 已经反映了第 1 次参数更新，ratio 偏离 1.0，裁剪机制正式起效！
            n_act = act_ids.size(0)
            total_inner_chunks = 0

            policy_bundle.model.train()
            for _ppo_ep in range(max(1, ppo_epochs)):
                optimizer.zero_grad()
                # 按 micro_rollout_bsz 分块做梯度累积：数学上完全等价于一整批反传，但峰值显存降为 1/4！
                for c_start in range(0, n_act, micro_rollout_bsz):
                    c_end = min(c_start + micro_rollout_bsz, n_act)
                    chunk_weight = float(c_end - c_start) / float(n_act)

                    new_lp, step_ent = _compute_sequence_log_probs(
                        policy_bundle,
                        act_ids[c_start:c_end],
                        act_mask[c_start:c_end],
                        act_slots[c_start:c_end],
                        temperature=temperature,
                    )
                    loss, m = compute_rl_policy_loss(
                        new_log_probs=new_lp,
                        old_log_probs=act_old_lp[c_start:c_end],
                        ref_log_probs=act_ref_lp[c_start:c_end],
                        advantages=act_adv[c_start:c_end],
                        step_entropies=step_ent,
                        clip_low=float(rl_cfg.get("clip_low", 0.2)),
                        clip_high=float(rl_cfg.get("clip_high", 0.28)),
                        kl_coef=float(rl_cfg.get("kl_coef", 0.04)),
                        entropy_coef=float(rl_cfg.get("entropy_coef", 0.005)),
                    )
                    (loss * chunk_weight).backward()
                    for k in step_metrics:
                        step_metrics[k] += m[k]
                    total_inner_chunks += 1

                torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
                optimizer.step()

            for k in step_metrics:
                step_metrics[k] /= float(max(total_inner_chunks, 1))
            scheduler.step()

        avg_log = {
            "stage": "rl_train",
            "algorithm": algorithm,
            "step": step,
            "rl_loss": round(step_metrics["rl_loss"], 5),
            "pg_loss": round(step_metrics["pg_loss"], 5),
            "kl_div": round(step_metrics["kl_div"], 5),
            "entropy": round(step_metrics["entropy"], 5),
            "clip_frac": round(step_metrics["clip_frac"], 5),
            "r_rel": round(float(r_rel.mean().item()), 5),
            "r_div": round(float(r_div.mean().item()), 5),
            "r_nov": round(float(r_nov.mean().item()), 5),
            "streak_rate": round(float(sum(streaks) / max(len(streaks), 1)), 5),
            "active_group_frac": round(active_frac, 5),
        }

        if step % log_every == 0 or step == 1:
            with log_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(avg_log) + "\n")
            pbar.set_postfix(
                rel=f"{avg_log['r_rel']:.3f}",
                div=f"{avg_log['r_div']:.3f}",
                nov=f"{avg_log['r_nov']:.3f}",
                clip=f"{avg_log['clip_frac']:.2f}",
            )

        # === 第 6 步：带相关性护栏（Guardrail）的验证集选优 ===
        # 只有当主指标 ndcg@K 守住 ndcg_floor（默认 >= SFT 的 92%）时，才按 val_reward_total 刷新 best！
        if eval_every > 0 and step % eval_every == 0:
            val_metrics = evaluate_model_on_dataset(
                policy_bundle, val_dataset, list_len=list_len, ks=eval_ks, reward_engine=reward_engine
            )
            with log_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"stage": "rl_val", "algorithm": algorithm, "step": step, **val_metrics}) + "\n")
            sc = val_metrics["val_reward_total"]
            cur_ndcg = float(val_metrics.get(f"ndcg@{list_len}", 0.0))
            if cur_ndcg >= ndcg_floor and sc > best_score:
                best_score = sc
                save_genrec_checkpoint(policy_bundle, out_path / "best", extra_meta={"val_metrics": val_metrics})
            policy_bundle.model.train()

    final_val = evaluate_model_on_dataset(
        policy_bundle, val_dataset, list_len=list_len, ks=eval_ks, reward_engine=reward_engine
    )
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"stage": "rl_val_final", "algorithm": algorithm, "step": max_steps, **final_val}) + "\n")

    sc = final_val["val_reward_total"]
    cur_ndcg = float(final_val.get(f"ndcg@{list_len}", 0.0))
    if (cur_ndcg >= ndcg_floor and sc >= best_score) or not (out_path / "best").exists():
        best_score = sc
        save_genrec_checkpoint(policy_bundle, out_path / "best", extra_meta={"val_metrics": final_val})
    save_genrec_checkpoint(policy_bundle, out_path / "last", extra_meta={"val_metrics": final_val})

    return {"algorithm": algorithm, "best_val_reward": best_score, "final_val": final_val}
