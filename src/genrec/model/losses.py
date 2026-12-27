"""Core SFT & Listwise RL Loss Functions.

Stage 1 SFT Loss Decomposition (operates directly on [B, K, M] candidate logits):
  1. L_NTP     : Standard autoregressive cross-entropy ONLY on genuine positive steps t < num_positives
                 (padded tail negative slots are strictly excluded so we never memorize random negatives!).
  2. L_Set     : Order-agnostic set loss ONLY on genuine positive steps t < num_positives:
                 L_Set = -mean_{t < pos_cnt} log( sum_{c in S_t} p_t(c) ),
                 where S_t = target_slots[b, t:pos_cnt] is the remaining unpicked positive set.
  3. L_Rank_KL : Teacher ranking distillation KL( softmax(s_teacher / T) || p_step0 )
                 across all M candidates so the LLM inherits full-pool calibration.

Stage 2 Listwise RL Loss (fixed list length K):
  - Asymmetric PPO Clip (DAPO Clip-Higher: [1 - clip_low, 1 + clip_high]) across multi-epoch inner updates
  - Reverse-KL regularization against frozen SFT reference policy (Schulman unbiased k3 estimator)
  - Entropy bonus to prevent early policy collapse
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


def compute_sft_losses(
    cand_logits: torch.Tensor,
    target_slots: torch.Tensor,
    teacher_scores: torch.Tensor,
    num_positives: torch.Tensor,
    w_ntp: float = 0.5,
    w_set: float = 0.5,
    w_rank_kl: float = 0.2,
    kl_temperature: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute decomposed SFT loss from pre-masked candidate logits [B, K, M].

    Args:
        cand_logits: [B, K, M] float32 candidate logits (already-picked slots masked to -1e9)
        target_slots: [B, K] target candidate slot indices in [0, M-1]
        teacher_scores: [B, M] pointwise teacher scores across the M candidates
        num_positives: [B] count of genuine positive items in target_slots[b, :pos_cnt]
    """
    bsz, list_len, _ = cand_logits.shape
    device = cand_logits.device
    log_probs = F.log_softmax(cand_logits.float(), dim=-1)  # [B, K, M]

    # 1 & 2. Supervise NTP and Order-Agnostic Set Loss STRICTLY on genuine positive steps (t < pos_cnt)
    ntp_losses = []
    set_losses = []
    for b in range(bsz):
        pos_cnt = int(min(max(num_positives[b].item(), 1), list_len))
        for t in range(pos_cnt):
            # NTP: exact next target token at step t
            ntp_losses.append(-log_probs[b, t, target_slots[b, t]])
            # Set Loss: probability mass on ALL remaining unpicked positive targets S_t
            rem_slots = target_slots[b, t:pos_cnt]
            log_mass = torch.logsumexp(log_probs[b, t, rem_slots], dim=0)
            set_losses.append(-log_mass)

    loss_ntp = torch.stack(ntp_losses).mean()
    loss_set = torch.stack(set_losses).mean()

    # 3. Teacher Rank-KL Distillation at step 0 (full M-candidate ranking distribution)
    t_temp = max(float(kl_temperature), 1e-4)
    teacher_probs = F.softmax(teacher_scores.to(device).float() / t_temp, dim=-1)  # [B, M]
    student_log_p0 = F.log_softmax(cand_logits[:, 0, :].float() / t_temp, dim=-1)  # [B, M]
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
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute Listwise GRPO/GDPO policy objective with Asymmetric PPO Clip-Higher, k3 KL & entropy bonus.

    Args:
        new_log_probs: [N, K] current policy log pi_theta(a_t | s, a_{<t})
        old_log_probs: [N, K] behavior policy log pi_old(a_t | s, a_{<t}) (detached)
        ref_log_probs: [N, K] frozen SFT reference log pi_ref(a_t | s, a_{<t}) (detached)
        advantages   : [N] list-level scalar advantage (GRPO or decoupled GDPO)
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
