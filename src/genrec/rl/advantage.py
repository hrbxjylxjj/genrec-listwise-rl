"""Multi-Objective Group Advantage Estimators: Naive GRPO vs Decoupled GDPO.

Why this comparison is central to modern RecSys RL:
- Naive GRPO: scalarizes R_g = sum_m w_m * r_{g,m}, then normalizes once across the G rollouts.
  If objective A (e.g. relevance) has 15x larger std than sparse objective B (e.g. long-tail novelty
  or dislike constraint), objective B's gradient gets drowned out!
- Decoupled GDPO: normalizes EACH objective m independently within the group:
      A_{g,m} = (r_{g,m} - mean_m) / (std_m + eps)
  and THEN aggregates:
      A_g = sum_m w_m * A_{g,m}
  giving every objective clean, scale-invariant credit assignment.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch


def compute_group_advantages(
    reward_dict: Dict[str, torch.Tensor],
    weights: Dict[str, float],
    algorithm: str = "gdpo",
    dynamic_sampling: bool = True,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute group-normalized advantages for a batch of B requests with G rollouts each.

    Args:
        reward_dict: dict mapping objective name -> tensor of shape [B, G]
        weights: dict mapping objective name -> scalar weight
        algorithm: "grpo" (scalarize then normalize) or "gdpo" (normalize each then aggregate)
        dynamic_sampling: if True, mark groups with near-zero reward variance as inactive (mask=0)

    Returns:
        advantages: [B, G] tensor
        active_mask: [B] float mask (1.0 for informative groups, 0.0 for zero-variance skipped groups)
    """
    obj_names = list(weights.keys())
    sample_t = reward_dict[obj_names[0]]
    bsz, g_size = sample_t.shape
    device = sample_t.device

    if algorithm == "grpo":
        total_r = torch.zeros((bsz, g_size), dtype=torch.float32, device=device)
        for name in obj_names:
            total_r = total_r + float(weights[name]) * reward_dict[name].float()
        mean_r = total_r.mean(dim=-1, keepdim=True)
        std_r = total_r.std(dim=-1, unbiased=False, keepdim=True)
        adv = (total_r - mean_r) / (std_r + eps)
        active = (std_r.squeeze(-1) > 1e-5).float() if dynamic_sampling else torch.ones(bsz, device=device)
        adv = adv * active.unsqueeze(-1)
        return adv, active

    if algorithm == "gdpo":
        adv = torch.zeros((bsz, g_size), dtype=torch.float32, device=device)
        any_var = torch.zeros(bsz, dtype=torch.bool, device=device)
        for name in obj_names:
            r_m = reward_dict[name].float()
            mean_m = r_m.mean(dim=-1, keepdim=True)
            std_m = r_m.std(dim=-1, unbiased=False, keepdim=True)
            has_var = (std_m.squeeze(-1) > 1e-5)
            any_var = any_var | has_var
            # Zero out contribution of completely constant objectives (avoid 0/eps noise)
            norm_m = torch.where(
                std_m > 1e-5,
                (r_m - mean_m) / (std_m + eps),
                torch.zeros_like(r_m),
            )
            adv = adv + float(weights[name]) * norm_m

        active = any_var.float() if dynamic_sampling else torch.ones(bsz, device=device)
        adv = adv * active.unsqueeze(-1)
        return adv, active

    raise ValueError(f"Unknown RL algorithm '{algorithm}'. Choose 'grpo' or 'gdpo'.")
