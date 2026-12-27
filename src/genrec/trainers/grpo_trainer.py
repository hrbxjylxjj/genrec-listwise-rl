"""Stage 2 Multi-Objective Listwise RL Trainer (GRPO vs Decoupled GDPO).

Pipeline per step:
1. Sample B requests, repeat each prompt G times -> [B*G, P].
2. Constrained stochastic rollout (duplicate-free, temperature T, chunked by `micro_rollout_bsz` to stay
   well within 24GB VRAM) -> chosen_slots [B*G, K], old_log_probs [B*G, K].
3. Score every rollout with ListwiseRewardEngine -> {relevance, diversity, novelty} of shape [B, G].
4. Compute group advantages via `grpo` (scalarized) or `gdpo` (per-objective normalized) + DAPO dynamic sampling.
5. Precompute frozen SFT reference log-probs once (no grad, chunked).
6. Run `ppo_epochs` (default 2) inner gradient updates over the collected rollouts so asymmetric
   PPO Clip-Higher [1 - clip_low, 1 + clip_high] genuinely activates on inner epochs >= 2!
7. Select best checkpoint using exact `ListwiseRewardEngine` score on validation split (100% train/val aligned).
"""

from __future__ import annotations

import json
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
    """Memory-safe forward pass returning constrained log_probs [N, K] & entropies [N, K]."""
    device = prompt_ids.device
    cand_ids_t = torch.tensor(bundle.cand_token_ids, dtype=torch.long, device=device)
    chosen_token_ids = cand_ids_t[chosen_slots]  # [N, K]
    list_len = chosen_slots.size(1)
    prompt_len = prompt_ids.size(1)

    full_ids = torch.cat([prompt_ids, chosen_token_ids], dim=1)
    full_mask = torch.cat(
        [prompt_mask, torch.ones((prompt_ids.size(0), list_len), dtype=prompt_mask.dtype, device=device)],
        dim=1,
    )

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

    chosen_lp = log_probs_all.gather(dim=-1, index=chosen_slots.unsqueeze(-1)).squeeze(-1)  # [N, K]
    step_ent = -(probs_all * log_probs_all.clamp(min=-30.0)).sum(dim=-1)  # [N, K]
    return chosen_lp, step_ent


@torch.no_grad()
def _chunked_rollout(
    bundle: GenRecModelBundle,
    rep_ids: torch.Tensor,
    rep_mask: torch.Tensor,
    list_len: int,
    temperature: float,
    chunk_size: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    all_slots, all_lps = [], []
    n = rep_ids.size(0)
    for s in range(0, n, chunk_size):
        slots, lps, _ = constrained_rollout(
            bundle=bundle,
            prompt_ids=rep_ids[s : s + chunk_size],
            attention_mask=rep_mask[s : s + chunk_size],
            list_len=list_len,
            temperature=temperature,
            greedy=False,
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

    trainable_params = [p for p in policy_bundle.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=float(rl_cfg.get("learning_rate", 3e-5)), weight_decay=0.01)

    ref_bundle.model.eval()
    for p in ref_bundle.model.parameters():
        p.requires_grad_(False)

    best_score = -1e9
    cursor = 0
    n_train = len(train_dataset)
    pbar = tqdm(range(1, max_steps + 1), desc=f"RL[{algorithm.upper()}]", leave=False)

    for step in pbar:
        samples = [train_dataset[(cursor + i) % n_train] for i in range(batch_size)]
        cursor = (cursor + batch_size) % n_train

        prompt_ids, prompt_mask = _pad_prompts(
            [s["prompt_ids"] for s in samples],
            pad_token_id=policy_bundle.tokenizer.pad_token_id,
            device=policy_bundle.device,
        )
        rep_ids = prompt_ids.repeat_interleave(group_size, dim=0)
        rep_mask = prompt_mask.repeat_interleave(group_size, dim=0)

        # 1. Collect rollouts under behavior policy pi_old
        chosen_slots, old_log_probs = _chunked_rollout(
            bundle=policy_bundle,
            rep_ids=rep_ids,
            rep_mask=rep_mask,
            list_len=list_len,
            temperature=temperature,
            chunk_size=micro_rollout_bsz,
        )

        # 2. Score every rollout with multi-objective listwise reward engine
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

        advantages, active_mask = compute_group_advantages(
            reward_dict={"relevance": r_rel, "diversity": r_div, "novelty": r_nov},
            weights=reward_weights,
            algorithm=algorithm,
            dynamic_sampling=bool(rl_cfg.get("dynamic_sampling", True)),
        )
        active_frac = float(active_mask.mean().item())

        # Keep only rollouts belonging to active (non-zero-variance) groups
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

            # 3. Compute frozen SFT reference log-probs once per step
            act_ref_lp = _chunked_ref_log_probs(
                ref_bundle, act_ids, act_mask, act_slots, temperature=temperature, chunk_size=micro_rollout_bsz
            )

            # 4. Multi-epoch PPO inner updates (makes Asymmetric Clip-Higher genuinely active!)
            n_act = act_ids.size(0)
            num_chunks = (n_act + micro_rollout_bsz - 1) // micro_rollout_bsz
            total_inner_chunks = 0

            policy_bundle.model.train()
            for _ppo_ep in range(max(1, ppo_epochs)):
                optimizer.zero_grad()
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

        if eval_every > 0 and step % eval_every == 0:
            val_metrics = evaluate_model_on_dataset(
                policy_bundle, val_dataset, list_len=list_len, ks=eval_ks, reward_engine=reward_engine
            )
            with log_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"stage": "rl_val", "algorithm": algorithm, "step": step, **val_metrics}) + "\n")
            sc = val_metrics["val_reward_total"]
            if sc > best_score:
                best_score = sc
                save_genrec_checkpoint(policy_bundle, out_path / "best", extra_meta={"val_metrics": val_metrics})
            policy_bundle.model.train()

    final_val = evaluate_model_on_dataset(
        policy_bundle, val_dataset, list_len=list_len, ks=eval_ks, reward_engine=reward_engine
    )
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"stage": "rl_val_final", "algorithm": algorithm, "step": max_steps, **final_val}) + "\n")

    sc = final_val["val_reward_total"]
    if sc >= best_score or not (out_path / "best").exists():
        best_score = sc
        save_genrec_checkpoint(policy_bundle, out_path / "best", extra_meta={"val_metrics": final_val})
    save_genrec_checkpoint(policy_bundle, out_path / "last", extra_meta={"val_metrics": final_val})

    return {"algorithm": algorithm, "best_val_reward": best_score, "final_val": final_val}
