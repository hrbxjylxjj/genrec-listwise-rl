"""Core SFT & Listwise RL Loss Functions.

Stage 1 SFT Loss Decomposition:
  1. L_NTP     : Standard autoregressive cross-entropy on the exact next target token.
  2. L_Set     : Order-agnostic set loss at each step t:
                 L_Set = -mean_t log( sum_{c in S_t} p_t(c) ),
                 where S_t is the set of remaining unpicked positive items.
                 Eliminates false penalties when a strong positive is ranked slightly earlier/later.
  3. L_Rank_KL : Teacher ranking distillation KL( softmax(s_teacher / T) || p_step0 )
                 across all M candidates so the LLM learns full-pool calibration.

Stage 2 Listwise RL Loss:
  - Asymmetric PPO Clip (DAPO Clip-Higher: [1 - clip_low, 1 + clip_high])
  - Dr. GRPO fixed denominator (mean over fixed list length K)
  - Reverse-KL regularization against frozen SFT reference policy (Schulman k3 estimator)
  - Entropy bonus to prevent early policy collapse
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F


def extract_candidate_step_logits(
    full_logits: torch.Tensor,
    prompt_len: int,
    list_len: int,
    cand_token_ids: List[int],
    target_slots: torch.Tensor,
    mask_already_picked: bool = True,
) -> torch.Tensor:
    """Slice logits for steps 0..K-1 over the M candidate tokens, masking already-picked items.

    Args:
        full_logits: [B, P + K, V]
        prompt_len: P (index P-1 predicts target slot 0)
        list_len: K
        cand_token_ids: list of M token IDs
        target_slots: [B, K] slot indices in [0, M-1]
        mask_already_picked: if True, mask slots target_slots[:, :t] at step t to -1e9

    Returns:
        cand_logits: [B, K, M] float32
    """
    device = full_logits.device
    cand_ids_t = torch.tensor(cand_token_ids, dtype=torch.long, device=device)
    step_logits = full_logits[:, prompt_len - 1 : prompt_len - 1 + list_len, :]  # [B, K, V]
    cand_logits = step_logits.index_select(dim=-1, index=cand_ids_t).float()  # [B, K, M]

    if mask_already_picked and list_len > 1:
        bsz, k_len, num_cands = cand_logits.shape
        picked_mask = torch.zeros((bsz, k_len, num_cands), dtype=torch.bool, device=device)
        for t in range(1, k_len):
            prev_slots = target_slots[:, :t]  # [B, t]
            picked_mask[:, t, :].scatter_(dim=1, index=prev_slots, value=True)
        cand_logits = cand_logits.masked_fill(picked_mask, -1e9)

    return cand_logits


def compute_sft_losses(
    full_logits: torch.Tensor,
    prompt_len: int,
    target_slots: torch.Tensor,
    teacher_scores: torch.Tensor,
    num_positives: torch.Tensor,
    cand_token_ids: List[int],
    w_ntp: float = 0.5,
    w_set: float = 0.5,
    w_rank_kl: float = 0.2,
    kl_temperature: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute decomposed SFT loss: w_ntp * L_NTP + w_set * L_Set + w_rank_kl * L_Rank_KL."""
    bsz, list_len = target_slots.shape
    device = full_logits.device

    cand_logits = extract_candidate_step_logits(
        full_logits=full_logits,
        prompt_len=prompt_len,
        list_len=list_len,
        cand_token_ids=cand_token_ids,
        target_slots=target_slots,
        mask_already_picked=True,
    )  # [B, K, M]
    log_probs = F.log_softmax(cand_logits, dim=-1)  # [B, K, M]

    # 1. Standard NTP Cross-Entropy on candidate pool
    ntp_nll = -log_probs.gather(dim=-1, index=target_slots.unsqueeze(-1)).squeeze(-1)  # [B, K]
    loss_ntp = ntp_nll.mean()

    # 2. Order-Agnostic Set Loss:
    # At step t, S_t = remaining unpicked positive target slots in target_slots[b, t:pos_cnt].
    # If all positives have already been picked (t >= pos_cnt), fall back to target_slots[b, t:].
    set_losses = []
    for b in range(bsz):
        pos_cnt = int(min(max(num_positives[b].item(), 1), list_len))
        for t in range(list_len):
            end_idx = pos_cnt if t < pos_cnt else list_len
            rem_slots = target_slots[b, t:end_idx]  # [R]
            # log( sum_{c in S_t} p_t(c) ) = logsumexp( log_p_t(c) )
            log_mass = torch.logsumexp(log_probs[b, t, rem_slots], dim=0)
            set_losses.append(-log_mass)
    loss_set = torch.stack(set_losses).mean()

    # 3. Teacher Rank-KL Distillation at step 0 (full M-candidate ranking distribution)
    t_temp = max(float(kl_temperature), 1e-4)
    teacher_probs = F.softmax(teacher_scores.to(device) / t_temp, dim=-1)  # [B, M]
    student_log_p0 = F.log_softmax(cand_logits[:, 0, :] / t_temp, dim=-1)  # [B, M]
    loss_kl = F.kl_div(student_log_p0, teacher_probs, reduction="batchmean") * (t_temp ** 2)

    total_loss = w_ntp * loss_ntp + w_set * loss_set + w_rank_kl * loss_kl
    metrics = {
        "loss": float(total_loss.detach().item()),
        "loss_ntp": float(loss_ntp.detach().item()),
        "loss_set": float(loss_set.detach().item()),
        "loss_rank_kl": float(loss_kl.detach().item()),
    }
    return total_loss, metrics


def compute_rl_policy_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    step_entropies: torch.Tensor,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    kl_coef: float = 0.04,
    entropy_coef: float = 0.005,
    use_dr_grpo_norm: bool = True,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute Listwise GRPO/GDPO policy objective with Clip-Higher, k3 KL & entropy bonus.

    Args:
        new_log_probs: [N, K] current policy log pi_theta(a_t | s, a_{<t})
        old_log_probs: [N, K] behavior policy log pi_old(a_t | s, a_{<t}) (detached)
        ref_log_probs: [N, K] frozen SFT reference log pi_ref(a_t | s, a_{<t}) (detached)
        advantages   : [N] list-level scalar advantage (either GRPO or GDPO)
        step_entropies: [N, K] current policy step entropy
    """
    log_ratio = (new_log_probs - old_log_probs.detach()).clamp(min=-10.0, max=10.0)
    ratio = log_ratio.exp()  # [N, K]

    adv = advantages.detach().unsqueeze(-1)  # [N, 1]
    surr1 = ratio * adv
    surr2 = ratio.clamp(1.0 - clip_low, 1.0 + clip_high) * adv
    pg_per_token = -torch.minimum(surr1, surr2)  # [N, K]

    # Schulman unbiased k3 KL estimator: exp(log_ref - log_new) - (log_ref - log_new) - 1 >= 0
    ref_diff = (ref_log_probs.detach() - new_log_probs).clamp(min=-10.0, max=10.0)
    kl_per_token = ref_diff.exp() - ref_diff - 1.0

    if use_dr_grpo_norm:
        # Dr. GRPO: normalize by fixed constant K (all rollouts here have fixed length K,
        # and explicit division by K makes length-invariance transparent)
        k_const = float(new_log_probs.size(1))
        pg_loss = pg_per_token.sum(dim=-1).mean() / k_const
        kl_loss = kl_per_token.sum(dim=-1).mean() / k_const
        ent_mean = step_entropies.sum(dim=-1).mean() / k_const
    else:
        pg_loss = pg_per_token.mean()
        kl_loss = kl_per_token.mean()
        ent_mean = step_entropies.mean()

    total_loss = pg_loss + kl_coef * kl_loss - entropy_coef * ent_mean

    with torch.no_grad():
        clip_frac = ((ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)).float().mean().item()

    metrics = {
        "rl_loss": float(total_loss.detach().item()),
        "pg_loss": float(pg_loss.detach().item()),
        "kl_div": float(kl_loss.detach().item()),
        "entropy": float(ent_mean.detach().item()),
        "clip_frac": float(clip_frac),
    }
    return total_loss, metrics
