"""Unit tests verifying core mathematical invariants of Set Loss, Constrained Mask, Rewards & GDPO."""

from __future__ import annotations

import math

import torch

from genrec.model.losses import compute_rl_policy_loss, compute_sft_losses
from genrec.model.wrapper import build_tiny_smoke_model, constrained_rollout
from genrec.rl.advantage import compute_group_advantages
from genrec.rl.rewards import ListwiseRewardEngine


def test_set_loss_less_than_or_equal_to_ntp() -> None:
    """Order-agnostic Set Loss sums prob mass over S_t >= single token y_t, so L_Set <= L_NTP always."""
    torch.manual_seed(0)
    bsz, p_len, k_len, vocab = 2, 5, 4, 20
    cand_token_ids = list(range(10, 18))  # M=8
    full_logits = torch.randn(bsz, p_len + k_len, vocab)
    target_slots = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], dtype=torch.long)
    teacher_scores = torch.randn(bsz, len(cand_token_ids))
    num_pos = torch.tensor([3, 4], dtype=torch.long)

    _, metrics = compute_sft_losses(
        full_logits=full_logits,
        prompt_len=p_len,
        target_slots=target_slots,
        teacher_scores=teacher_scores,
        num_positives=num_pos,
        cand_token_ids=cand_token_ids,
        w_ntp=0.5,
        w_set=0.5,
        w_rank_kl=0.2,
    )
    assert metrics["loss_set"] <= metrics["loss_ntp"] + 1e-6
    assert metrics["loss_rank_kl"] >= 0.0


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
    """When obj B has 100x smaller scale than obj A, naive GRPO is dominated by A while GDPO preserves B."""
    # Rollout 0: slightly better rel (+0.1), terrible novelty (0.0)
    # Rollout 1: slightly worse rel (-0.1), huge relative novelty (+0.005)
    r_rel = torch.tensor([[0.60, 0.40, 0.50, 0.50]])     # std ~ 0.07
    r_nov = torch.tensor([[0.000, 0.005, 0.002, 0.002]]) # std ~ 0.0018 (40x smaller!)

    weights = {"relevance": 0.4, "novelty": 0.6}
    adv_grpo, _ = compute_group_advantages({"relevance": r_rel, "novelty": r_nov}, weights, algorithm="grpo")
    adv_gdpo, _ = compute_group_advantages({"relevance": r_rel, "novelty": r_nov}, weights, algorithm="gdpo")

    # Under naive GRPO, rollout 0 still beats rollout 1 because r_rel's raw variance drowns r_nov!
    assert adv_grpo[0, 0].item() > adv_grpo[0, 1].item()
    # Under decoupled GDPO, rollout 1 beats rollout 0 because w_nov=0.6 > w_rel=0.4 after scale normalization!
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

    # Same set of items, different order: [Action, Action, Comedy, Drama] vs [Action, Comedy, Action, Drama]
    r_streak = engine.score_list(cands, rels, [0, 1, 2, 3])
    r_interleaved = engine.score_list(cands, rels, [0, 2, 1, 3])

    assert r_streak.streak_count == 1
    assert r_interleaved.streak_count == 0
    assert r_interleaved.diversity > r_streak.diversity
    assert math.isclose(r_streak.relevance, r_interleaved.relevance, abs_tol=1e-6)


def test_rl_policy_loss_zero_kl_when_new_equals_ref() -> None:
    lp = torch.tensor([[-1.2, -0.8, -0.5], [-0.9, -1.1, -0.7]], requires_grad=True)
    adv = torch.tensor([1.0, -1.0])
    ent = torch.full_like(lp, 1.5)
    loss, m = compute_rl_policy_loss(lp, lp.detach(), lp.detach(), adv, ent)
    loss.backward()
    assert abs(m["kl_div"]) < 1e-6
    assert m["clip_frac"] == 0.0
    assert lp.grad is not None and torch.isfinite(lp.grad).all()
