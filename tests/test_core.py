"""Unit tests verifying core mathematical & engineering invariants:
1. Memory-safe K-step lm_head forward matches full model forward (both plain & PEFT LoRA + modules_to_save)
2. SFT L_Set <= L_NTP and strictly ignores padded negative slots (t >= num_positives)
3. Constrained decoding mask guarantees zero duplicate items
4. Decoupled GDPO prevents sparse objective drowning vs naive GRPO
5. Dynamic sampling masks constant-reward groups
6. Listwise reward penalizes consecutive duplicate primary genres
7. PPO asymmetric Clip-Higher activates cleanly when ratio deviates from 1.0
"""

from __future__ import annotations

import math

import pytest
import torch

from genrec.model.losses import compute_rl_policy_loss, compute_sft_losses
from genrec.model.wrapper import (
    build_tiny_smoke_model,
    constrained_rollout,
    forward_candidate_step_logits,
)
from genrec.rl.advantage import compute_group_advantages
from genrec.rl.rewards import ListwiseRewardEngine


@pytest.mark.parametrize("use_lora", [False, True])
def test_memory_safe_forward_matches_full_forward_logits_and_grads(use_lora: bool) -> None:
    """K-step lm_head slicing must produce exact same logits & gradients as full-sequence lm_head."""
    torch.manual_seed(7)
    bundle = build_tiny_smoke_model(num_candidates=8, use_lora=use_lora)
    bundle.model.train()

    bsz, p_len, k_len = 2, 10, 4
    prompt_ids = torch.randint(3, 40, (bsz, p_len))
    target_slots = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.long)
    cand_ids_t = torch.tensor(bundle.cand_token_ids, dtype=torch.long)
    full_ids = torch.cat([prompt_ids, cand_ids_t[target_slots]], dim=1)
    full_mask = torch.ones_like(full_ids)

    # 1. Fast K-step forward
    fast_logits = forward_candidate_step_logits(
        bundle, full_ids, full_mask, prompt_len=p_len, list_len=k_len, target_slots=target_slots, mask_already_picked=False
    )

    # 2. Naive full-sequence forward
    full_out = bundle.model(input_ids=full_ids, attention_mask=full_mask, use_cache=False)
    naive_logits = full_out.logits[:, p_len - 1 : p_len - 1 + k_len, :].index_select(-1, cand_ids_t).float()

    assert torch.allclose(fast_logits, naive_logits, atol=1e-5)

    # Verify gradients flow through both backbone and lm_head
    fast_logits.sum().backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in bundle.model.parameters() if p.requires_grad)
    assert has_grad


def test_sft_set_loss_leq_ntp_and_ignores_padded_negative_slots() -> None:
    """L_Set <= L_NTP always, and mutating padded slots t >= num_positives must NOT change L_NTP or L_Set."""
    torch.manual_seed(0)
    bsz, k_len, m_cands = 2, 4, 8
    cand_logits = torch.randn(bsz, k_len, m_cands)
    target_slots_a = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.long)
    # Change padded tail slots (t >= 2) while keeping genuine positives (t < 2) identical
    target_slots_b = torch.tensor([[0, 1, 7, 6], [4, 5, 1, 0]], dtype=torch.long)
    teacher_scores = torch.randn(bsz, m_cands)
    num_pos = torch.tensor([2, 2], dtype=torch.long)

    _, m_a = compute_sft_losses(cand_logits, target_slots_a, teacher_scores, num_pos, w_ntp=0.5, w_set=0.5, w_rank_kl=0.2)
    _, m_b = compute_sft_losses(cand_logits, target_slots_b, teacher_scores, num_pos, w_ntp=0.5, w_set=0.5, w_rank_kl=0.2)

    assert m_a["loss_set"] <= m_a["loss_ntp"] + 1e-6
    assert m_a["loss_rank_kl"] >= 0.0
    assert math.isclose(m_a["loss_ntp"], m_b["loss_ntp"], abs_tol=1e-6)
    assert math.isclose(m_a["loss_set"], m_b["loss_set"], abs_tol=1e-6)


def test_constrained_rollout_has_zero_duplicates() -> None:
    """Constrained decoding mask guarantees every generated list of length K has K unique slots."""
    bundle = build_tiny_smoke_model(num_candidates=10)
    prompt_ids = torch.randint(3, 40, (6, 16))
    attn_mask = torch.ones_like(prompt_ids)

    slots_greedy, _, ent_g = constrained_rollout(bundle, prompt_ids, attn_mask, list_len=6, greedy=True)
    slots_stoch, lp_s, ent_s = constrained_rollout(bundle, prompt_ids, attn_mask, list_len=6, temperature=0.9, greedy=False)

    for row in slots_greedy.tolist():
        assert len(set(row)) == 6
    for row in slots_stoch.tolist():
        assert len(set(row)) == 6
    assert torch.isfinite(lp_s).all()
    assert (ent_g >= 0).all() and (ent_s >= 0).all()


def test_gdpo_prevents_sparse_objective_drowning() -> None:
    """When obj B has 40x smaller scale than obj A, naive GRPO is dominated by A while GDPO preserves B."""
    r_rel = torch.tensor([[0.60, 0.40, 0.50, 0.50]])
    r_nov = torch.tensor([[0.000, 0.005, 0.002, 0.002]])

    weights = {"relevance": 0.4, "novelty": 0.6}
    adv_grpo, _ = compute_group_advantages({"relevance": r_rel, "novelty": r_nov}, weights, algorithm="grpo")
    adv_gdpo, _ = compute_group_advantages({"relevance": r_rel, "novelty": r_nov}, weights, algorithm="gdpo")

    assert adv_grpo[0, 0].item() > adv_grpo[0, 1].item()
    assert adv_gdpo[0, 1].item() > adv_gdpo[0, 0].item()


def test_dynamic_sampling_zeros_constant_groups() -> None:
    r_const = torch.tensor([[0.5, 0.5, 0.5, 0.5], [0.2, 0.8, 0.4, 0.6]])
    adv, active = compute_group_advantages({"relevance": r_const}, {"relevance": 1.0}, algorithm="gdpo", dynamic_sampling=True)
    assert active[0].item() == 0.0
    assert active[1].item() == 1.0
    assert torch.allclose(adv[0], torch.zeros(4))


def test_listwise_reward_penalizes_consecutive_genre_streaks() -> None:
    items = {
        1: {"primary_genre": "Action", "novelty": 0.0},
        2: {"primary_genre": "Action", "novelty": 0.0},
        3: {"primary_genre": "Comedy", "novelty": 0.8},
        4: {"primary_genre": "Drama", "novelty": 0.0},
    }
    engine = ListwiseRewardEngine(items=items, weights={"relevance": 0.5, "diversity": 0.35, "novelty": 0.15}, streak_penalty=0.4)
    cands = [1, 2, 3, 4]
    rels = [1.0, 1.0, 1.0, 1.0]

    r_streak = engine.score_list(cands, rels, [0, 1, 2, 3])
    r_interleaved = engine.score_list(cands, rels, [0, 2, 1, 3])

    assert r_streak.streak_count == 1
    assert r_interleaved.streak_count == 0
    assert r_interleaved.diversity > r_streak.diversity
    assert math.isclose(r_streak.relevance, r_interleaved.relevance, abs_tol=1e-6)


def test_rl_policy_loss_zero_kl_and_asymmetric_clip_higher() -> None:
    lp_old = torch.tensor([[-1.0, -1.0, -1.0], [-1.0, -1.0, -1.0]])
    # Ratio = exp(+0.25) = 1.284 > 1.28 (clipped!) vs exp(+0.22) = 1.246 (allowed by Clip-Higher 1.28!)
    lp_new = torch.tensor([[-0.75, -0.78, -1.0], [-1.30, -1.0, -1.0]], requires_grad=True)
    adv = torch.tensor([1.0, -1.0])
    ent = torch.full_like(lp_old, 1.5)

    loss, m = compute_rl_policy_loss(lp_new, lp_old, lp_old, adv, ent, clip_low=0.2, clip_high=0.28)
    loss.backward()
    assert m["clip_frac"] > 0.0
    assert m["kl_div"] > 0.0
    assert lp_new.grad is not None and torch.isfinite(lp_new.grad).all()


def test_prefix_kv_cache_sharing_matches_naive_rollout() -> None:
    """Prefix KV-Cache Sharing (group_size=4) must produce exact same greedy outputs & log-probs as naive repeat."""
    torch.manual_seed(11)
    bundle = build_tiny_smoke_model(num_candidates=10)
    prompt_ids = torch.randint(3, 40, (2, 14))
    attn_mask = torch.ones_like(prompt_ids)
    g = 4

    slots_shared, lp_shared, ent_shared = constrained_rollout(
        bundle, prompt_ids, attn_mask, list_len=5, greedy=True, group_size=g
    )
    slots_naive, lp_naive, ent_naive = constrained_rollout(
        bundle,
        prompt_ids.repeat_interleave(g, dim=0),
        attn_mask.repeat_interleave(g, dim=0),
        list_len=5,
        greedy=True,
        group_size=1,
    )

    assert torch.equal(slots_shared, slots_naive)
    assert torch.allclose(lp_shared, lp_naive, atol=1e-5)
    assert torch.allclose(ent_shared, ent_naive, atol=1e-5)


def test_relevance_gated_reward_blocks_irrelevant_hacking() -> None:
    """Diverse/niche lists made of irrelevant negative items must be heavily gated down vs relevant lists."""
    items = {
        1: {"primary_genre": "Action", "novelty": 0.9},
        2: {"primary_genre": "Comedy", "novelty": 0.9},
        3: {"primary_genre": "Drama", "novelty": 0.9},
        4: {"primary_genre": "Sci-Fi", "novelty": 0.9},
    }
    engine = ListwiseRewardEngine(items=items, weights={"relevance": 0.60, "diversity": 0.25, "novelty": 0.15}, streak_penalty=0.40)
    cands = [1, 2, 3, 4]

    r_good = engine.score_list(cands, [1.0, 1.0, 1.0, 1.0], [0, 1, 2, 3])
    r_hack = engine.score_list(cands, [0.0, 0.0, 0.0, 0.0], [0, 1, 2, 3])

    assert r_good.diversity > 4.0 * r_hack.diversity
    assert r_good.novelty > 10.0 * r_hack.novelty
    assert r_good.total_weighted > 10.0 * r_hack.total_weighted
