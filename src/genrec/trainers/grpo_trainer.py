"""Stage 2 Multi-Objective Listwise RL Trainer (GRPO vs Decoupled GDPO).

Pipeline per step:
1. Sample B requests, repeat each prompt G times -> [B*G, P].
2. Constrained stochastic rollout (duplicate-free, temperature T) -> chosen_slots [B*G, K], old_log_probs [B*G, K].
3. Score every rollout with ListwiseRewardEngine -> {relevance, diversity, novelty} of shape [B, G].
4. Compute group advantages via `grpo` (scalarized) or `gdpo` (per-objective normalized) + DAPO dynamic sampling.
5. Recompute policy log-probs + frozen SFT reference log-probs under the identical constrained mask.
6. Optimize PPO Clip-Higher + Schulman k3 KL + Entropy bonus with Dr. GRPO fixed denominator.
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
from genrec.model.losses import compute_rl_policy_loss, extract_candidate_step_logits
from genrec.model.wrapper import GenRecModelBundle, constrained_rollout, save_genrec_checkpoint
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
    """Single teacher-forced forward pass returning constrained log_probs [N, K] & entropies [N, K]."""
    device = prompt_ids.device
    cand_ids_t = torch.tensor(bundle.cand_token_ids, dtype=torch.long, device=device)
    chosen_token_ids = cand_ids_t[chosen_slots]  # [N, K]
    list_len = chosen_slots.size(1)
    prompt_len = prompt_ids.size(1)

    full_ids = torch.cat([prompt_ids, chosen_token_ids], dim=1)
    full_mask = torch.cat([prompt_mask, torch.ones((prompt_ids.size(0), list_len), dtype=prompt_mask.dtype, device=device)], dim=1)

    outputs = bundle.model(input_ids=full_ids, attention_mask=full_mask, use_cache=False)
    cand_logits = extract_candidate_step_logits(
        full_logits=outputs.logits,
        prompt_len=prompt_len,
        list_len=list_len,
        cand_token_ids=bundle.cand_token_ids,
        target_slots=chosen_slots,
        mask_already_picked=True,
    )  # [N, K, M]

    scaled = cand_logits / max(temperature, 1e-4)
    log_probs_all = F.log_softmax(scaled, dim=-1)
    probs_all = log_probs_all.exp()

    chosen_lp = log_probs_all.gather(dim=-1, index=chosen_slots.unsqueeze(-1)).squeeze(-1)  # [N, K]
    step_ent = -(probs_all * log_probs_all.clamp(min=-30.0)).sum(dim=-1)  # [N, K]
    return chosen_lp, step_ent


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
    grad_accum = int(rl_cfg.get("grad_accum_steps", 2))
    temperature = float(rl_cfg.get("temperature", 0.9))
    max_grad_norm = float(rl_cfg.get("max_grad_norm", 1.0))
    log_every = int(rl_cfg.get("log_every", 10))
    eval_every = int(rl_cfg.get("eval_every", 50))
    list_len = int(cfg["data"]["list_len"])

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

    def composite_val_score(vm: Dict[str, float]) -> float:
        return (
            reward_weights["relevance"] * vm.get(f"ndcg@{list_len}", 0.0)
            + reward_weights["diversity"] * vm.get("genre_diversity", 0.0)
            + reward_weights["novelty"] * vm.get("long_tail_novelty", 0.0)
        )

    best_score = -1e9
    cursor = 0
    n_train = len(train_dataset)
    pbar = tqdm(range(1, max_steps + 1), desc=f"RL[{algorithm.upper()}]", leave=False)

    for step in pbar:
        optimizer.zero_grad()
        step_logs: Dict[str, float] = {
            "rl_loss": 0.0,
            "pg_loss": 0.0,
            "kl_div": 0.0,
            "entropy": 0.0,
            "clip_frac": 0.0,
            "r_rel": 0.0,
            "r_div": 0.0,
            "r_nov": 0.0,
            "streak_rate": 0.0,
            "active_group_frac": 0.0,
        }
        valid_micros = 0

        for _ in range(grad_accum):
            samples = [train_dataset[(cursor + i) % n_train] for i in range(batch_size)]
            cursor = (cursor + batch_size) % n_train

            prompt_ids, prompt_mask = _pad_prompts(
                [s["prompt_ids"] for s in samples],
                pad_token_id=policy_bundle.tokenizer.pad_token_id,
                device=policy_bundle.device,
            )
            # Repeat each request G times for group rollout
            rep_ids = prompt_ids.repeat_interleave(group_size, dim=0)
            rep_mask = prompt_mask.repeat_interleave(group_size, dim=0)

            chosen_slots, old_log_probs, _ = constrained_rollout(
                bundle=policy_bundle,
                prompt_ids=rep_ids,
                attention_mask=rep_mask,
                list_len=list_len,
                temperature=temperature,
                greedy=False,
            )

            # Evaluate every rollout with the multi-objective listwise reward engine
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
            step_logs["r_rel"] += float(r_rel.mean().item())
            step_logs["r_div"] += float(r_div.mean().item())
            step_logs["r_nov"] += float(r_nov.mean().item())
            step_logs["streak_rate"] += float(sum(streaks) / max(len(streaks), 1))
            step_logs["active_group_frac"] += active_frac

            if active_frac <= 0.0:
                continue

            policy_bundle.model.train()
            new_log_probs, step_ent = _compute_sequence_log_probs(
                policy_bundle, rep_ids, rep_mask, chosen_slots, temperature=temperature
            )
            with torch.no_grad():
                ref_log_probs, _ = _compute_sequence_log_probs(
                    ref_bundle, rep_ids, rep_mask, chosen_slots, temperature=temperature
                )

            loss, m = compute_rl_policy_loss(
                new_log_probs=new_log_probs,
                old_log_probs=old_log_probs,
                ref_log_probs=ref_log_probs,
                advantages=advantages.reshape(-1),
                step_entropies=step_ent,
                clip_low=float(rl_cfg.get("clip_low", 0.2)),
                clip_high=float(rl_cfg.get("clip_high", 0.28)),
                kl_coef=float(rl_cfg.get("kl_coef", 0.04)),
                entropy_coef=float(rl_cfg.get("entropy_coef", 0.005)),
                use_dr_grpo_norm=bool(rl_cfg.get("use_dr_grpo_norm", True)),
            )

            (loss / grad_accum).backward()
            for k in ["rl_loss", "pg_loss", "kl_div", "entropy", "clip_frac"]:
                step_logs[k] += m[k]
            valid_micros += 1

        if valid_micros > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
            optimizer.step()

        denom_all = float(grad_accum)
        denom_valid = float(max(valid_micros, 1))
        avg_log = {
            "stage": "rl_train",
            "algorithm": algorithm,
            "step": step,
            "rl_loss": round(step_logs["rl_loss"] / denom_valid, 5),
            "pg_loss": round(step_logs["pg_loss"] / denom_valid, 5),
            "kl_div": round(step_logs["kl_div"] / denom_valid, 5),
            "entropy": round(step_logs["entropy"] / denom_valid, 5),
            "clip_frac": round(step_logs["clip_frac"] / denom_valid, 5),
            "r_rel": round(step_logs["r_rel"] / denom_all, 5),
            "r_div": round(step_logs["r_div"] / denom_all, 5),
            "r_nov": round(step_logs["r_nov"] / denom_all, 5),
            "streak_rate": round(step_logs["streak_rate"] / denom_all, 5),
            "active_group_frac": round(step_logs["active_group_frac"] / denom_all, 5),
        }

        if step % log_every == 0 or step == 1:
            with log_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(avg_log) + "\n")
            pbar.set_postfix(
                rel=f"{avg_log['r_rel']:.3f}",
                div=f"{avg_log['r_div']:.3f}",
                nov=f"{avg_log['r_nov']:.3f}",
                ent=f"{avg_log['entropy']:.2f}",
            )

        if eval_every > 0 and step % eval_every == 0:
            val_metrics = evaluate_model_on_dataset(policy_bundle, val_dataset, list_len=list_len)
            with log_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"stage": "rl_val", "algorithm": algorithm, "step": step, **val_metrics}) + "\n")
            sc = composite_val_score(val_metrics)
            if sc > best_score:
                best_score = sc
                save_genrec_checkpoint(policy_bundle, out_path / "best", extra_meta={"val_metrics": val_metrics})

    # Final evaluation & save
    final_val = evaluate_model_on_dataset(policy_bundle, val_dataset, list_len=list_len)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"stage": "rl_val_final", "algorithm": algorithm, "step": max_steps, **final_val}) + "\n")

    sc = composite_val_score(final_val)
    if sc >= best_score or not (out_path / "best").exists():
        best_score = sc
        save_genrec_checkpoint(policy_bundle, out_path / "best", extra_meta={"val_metrics": final_val})
    save_genrec_checkpoint(policy_bundle, out_path / "last", extra_meta={"val_metrics": final_val})

    return {"algorithm": algorithm, "best_composite": best_score, "final_val": final_val}
