"""Prompt formatter & PyTorch Dataset for Candidate-Index Generative Reranking.

Each candidate slot j in [0, M-1] is bound to a native pretrained single-character token (`A..Z`, `a..z`, `0..9`).
Using native pretrained tokens avoids embedding symmetry collapse and preserves full pretrained orthogonality.
Shuffling candidates during training breaks position bias and forces semantic + preference attention.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import Dataset

SLOT_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"


def make_candidate_tokens(num_candidates: int) -> List[str]:
    if num_candidates > len(SLOT_ALPHABET):
        raise ValueError(f"num_candidates={num_candidates} exceeds SLOT_ALPHABET size {len(SLOT_ALPHABET)}")
    return [SLOT_ALPHABET[i] for i in range(num_candidates)]


def resolve_candidate_token_ids(tokenizer: Any, cand_tokens: List[str]) -> List[int]:
    """Resolve each native single-character slot token to its unique vocab ID."""
    ids: List[int] = []
    for tok in cand_tokens:
        enc = tokenizer.encode(tok, add_special_tokens=False)
        if len(enc) == 1:
            tid = int(enc[0])
        else:
            tid = int(tokenizer.convert_tokens_to_ids(tok))
        ids.append(tid)
    if len(set(ids)) != len(ids):
        raise ValueError(f"Candidate token IDs are not unique: {list(zip(cand_tokens, ids))}")
    return ids


def format_ranking_prompt(
    history: List[List[Any]],
    candidates: List[int],
    items: Dict[int, Dict[str, Any]],
    cand_tokens: List[str],
    list_len: int,
    teacher_scores: Optional[List[float]] = None,
    max_history: int = 8,
) -> str:
    hist_lines = []
    for hid, rating in history[-max_history:]:
        meta = items[int(hid)]
        g_str = "/".join(meta["genres"][:2])
        hist_lines.append(f"- {meta['title']} [{g_str}] (rating:{int(rating)})")

    cand_lines = []
    for slot_idx, cid in enumerate(candidates):
        meta = items[int(cid)]
        g_str = "/".join(meta["genres"][:2])
        nov = float(meta.get("novelty", 0.0))
        pop = int(meta.get("popularity", 0))
        pop_tag = "niche" if nov >= 0.30 else ("high" if pop >= 300 else "mid")
        if teacher_scores is not None:
            feat_str = f"score={float(teacher_scores[slot_idx]):.2f} pop={pop_tag}"
        else:
            feat_str = f"pop={pop_tag}"
        # Causal Letter-Last (1-Hop): place the slot letter AFTER title/genre/score/pop
        # so causal attention lets the letter token directly encode its own movie features.
        cand_lines.append(f"- {meta['title']} [{g_str}] {feat_str} => {cand_tokens[slot_idx]}")

    return (
        "Task: Rank the best ordered list of "
        f"{list_len} movies for the user balancing upstream relevance score, genre diversity (avoid consecutive duplicate genres), and niche discovery.\n"
        "User Recent History:\n"
        + "\n".join(hist_lines)
        + "\nCandidate Movies:\n"
        + "\n".join(cand_lines)
        + f"\nRecommended Top {list_len} Candidate Letters:\n"
    )


class RankingDataset(Dataset):
    """Dataset yielding tokenized prompt + target candidate slot indices + teacher scores."""

    def __init__(
        self,
        jsonl_path: str | Path,
        items_path: str | Path,
        tokenizer: Any,
        num_candidates: int,
        list_len: int,
        max_prompt_tokens: int = 1024,
        shuffle_candidates: bool = False,
        seed: int = 42,
    ) -> None:
        self.rows: List[Dict[str, Any]] = []
        with Path(jsonl_path).open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.rows.append(json.loads(line))
        raw_items = json.loads(Path(items_path).read_text(encoding="utf-8"))
        self.items = {int(k): v for k, v in raw_items.items()}
        self.tokenizer = tokenizer
        self.num_candidates = num_candidates
        self.list_len = list_len
        self.max_prompt_tokens = max_prompt_tokens
        self.shuffle_candidates = shuffle_candidates
        self.cand_tokens = make_candidate_tokens(num_candidates)
        self.cand_token_ids = resolve_candidate_token_ids(tokenizer, self.cand_tokens)
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[idx]
        candidates = list(row["candidates"])
        relevances = list(row["relevances"])
        teacher_scores = list(row.get("teacher_scores", relevances))

        if self.shuffle_candidates:
            perm = list(range(len(candidates)))
            self.rng.shuffle(perm)
            candidates = [candidates[i] for i in perm]
            relevances = [relevances[i] for i in perm]
            teacher_scores = [teacher_scores[i] for i in perm]

        item_to_slot = {cid: s for s, cid in enumerate(candidates)}
        target_slots = [item_to_slot[tid] for tid in row["target_items"][: self.list_len]]
        target_token_ids = [self.cand_token_ids[s] for s in target_slots]

        prompt = format_ranking_prompt(
            row["history"],
            candidates,
            self.items,
            self.cand_tokens,
            self.list_len,
            teacher_scores=teacher_scores,
        )
        prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        if len(prompt_ids) > self.max_prompt_tokens:
            # Keep the tail (candidate list + instruction cue) intact while trimming oldest history
            prompt_ids = prompt_ids[-self.max_prompt_tokens :]

        return {
            "prompt_ids": prompt_ids,
            "target_slots": target_slots,
            "target_token_ids": target_token_ids,
            "candidates": candidates,
            "relevances": relevances,
            "teacher_scores": teacher_scores,
            "num_positives": int(row["num_positives"]),
            "user_id": int(row["user_id"]),
        }


def collate_sft_batch(batch: List[Dict[str, Any]], pad_token_id: int) -> Dict[str, Any]:
    """Left-pad prompts + append K target tokens so step-t logits align cleanly across the batch."""
    max_p = max(len(x["prompt_ids"]) for x in batch)
    list_len = len(batch[0]["target_token_ids"])

    input_ids_list = []
    attn_mask_list = []
    target_slots_list = []
    teacher_scores_list = []
    relevances_list = []
    num_pos_list = []

    for x in batch:
        p = x["prompt_ids"]
        pad_len = max_p - len(p)
        seq = [pad_token_id] * pad_len + p + x["target_token_ids"]
        mask = [0] * pad_len + [1] * (len(p) + list_len)
        input_ids_list.append(seq)
        attn_mask_list.append(mask)
        target_slots_list.append(x["target_slots"])
        teacher_scores_list.append(x["teacher_scores"])
        relevances_list.append(x["relevances"])
        num_pos_list.append(x["num_positives"])

    return {
        "input_ids": torch.tensor(input_ids_list, dtype=torch.long),
        "attention_mask": torch.tensor(attn_mask_list, dtype=torch.long),
        "prompt_len": max_p,  # Position where target_token_0 is predicted is (max_p - 1)
        "target_slots": torch.tensor(target_slots_list, dtype=torch.long),
        "teacher_scores": torch.tensor(teacher_scores_list, dtype=torch.float32),
        "relevances": torch.tensor(relevances_list, dtype=torch.float32),
        "num_positives": torch.tensor(num_pos_list, dtype=torch.long),
    }
