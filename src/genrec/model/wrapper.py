"""LLM + LoRA + Single Candidate-Index Token Expansion + Constrained Listwise Decoding.

Core design:
- Expands the LLM vocabulary with M special index tokens `<CAND_00> .. <CAND_{M-1}>`.
- Initializes new token embeddings from the mean of existing embeddings (zero-shock startup).
- Enforces step-wise constrained decoding masks during both greedy inference and stochastic RL rollouts,
  guaranteeing zero duplicate items and zero out-of-pool hallucinations.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from genrec.data.dataset import make_candidate_tokens


@dataclass
class GenRecModelBundle:
    model: nn.Module
    tokenizer: Any
    cand_token_ids: List[int]
    num_candidates: int
    device: torch.device


class SimpleCharTokenizer:
    """Zero-dependency offline tokenizer used ONLY in CPU smoke tests (no HuggingFace download)."""

    def __init__(self, num_candidates: int) -> None:
        self.pad_token = "<PAD>"
        self.eos_token = "<EOS>"
        self.unk_token = "<UNK>"
        vocab = [self.pad_token, self.eos_token, self.unk_token]
        # Printable ASCII + basic punctuation
        vocab.extend([chr(c) for c in range(32, 127)] + ["\n"])
        self.cand_tokens = make_candidate_tokens(num_candidates)
        vocab.extend(self.cand_tokens)
        self._tok2id = {t: i for i, t in enumerate(vocab)}
        self._id2tok = {i: t for i, t in enumerate(vocab)}
        self.pad_token_id = self._tok2id[self.pad_token]
        self.eos_token_id = self._tok2id[self.eos_token]
        self.padding_side = "left"

    def __len__(self) -> int:
        return len(self._tok2id)

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._tok2id.get(tok, self._tok2id[self.unk_token])

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids: List[int] = []
        i = 0
        n = len(text)
        while i < n:
            if text[i : i + 6] == "<CAND_" and i + 9 <= n and text[i + 8] == ">":
                tok = text[i : i + 9]
                if tok in self._tok2id:
                    ids.append(self._tok2id[tok])
                    i += 9
                    continue
            ch = text[i]
            ids.append(self._tok2id.get(ch, self._tok2id[self.unk_token]))
            i += 1
        return ids

    def save_pretrained(self, save_dir: str | Path) -> None:
        p = Path(save_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "simple_tokenizer.json").write_text(
            json.dumps({"num_candidates": len(self.cand_tokens)}, indent=2),
            encoding="utf-8",
        )


def _resolve_dtype(dtype_str: str, device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    return mapping.get(dtype_str, torch.bfloat16)


def _init_added_embeddings(model: nn.Module, old_vocab_size: int) -> None:
    """Initialize newly added <CAND_i> input/output embeddings with mean existing vectors."""
    in_emb = model.get_input_embeddings()
    with torch.no_grad():
        mean_in = in_emb.weight[:old_vocab_size].mean(dim=0, keepdim=True)
        in_emb.weight[old_vocab_size:] = mean_in

    out_emb = model.get_output_embeddings()
    if out_emb is not None and out_emb.weight.data_ptr() != in_emb.weight.data_ptr():
        with torch.no_grad():
            mean_out = out_emb.weight[:old_vocab_size].mean(dim=0, keepdim=True)
            out_emb.weight[old_vocab_size:] = mean_out


def load_genrec_model(
    cfg: Dict[str, Any],
    device: torch.device,
    trainable: bool = True,
) -> GenRecModelBundle:
    """Load Qwen backbone, expand vocab with <CAND_00>..<CAND_{M-1}>, and attach LoRA."""
    model_cfg = cfg["model"]
    num_candidates = int(cfg["data"]["num_candidates"])
    dtype = _resolve_dtype(model_cfg.get("dtype", "bfloat16"), device)

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["model_name"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    old_vocab = len(tokenizer)
    cand_tokens = make_candidate_tokens(num_candidates)
    num_added = tokenizer.add_special_tokens({"additional_special_tokens": cand_tokens})

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["model_name"],
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    if num_added > 0:
        model.resize_token_embeddings(len(tokenizer))
        _init_added_embeddings(model, old_vocab)

    if model_cfg.get("use_lora", True):
        lora_cfg = LoraConfig(
            r=int(model_cfg.get("lora_r", 16)),
            lora_alpha=int(model_cfg.get("lora_alpha", 32)),
            lora_dropout=float(model_cfg.get("lora_dropout", 0.05)),
            target_modules=list(model_cfg.get("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])),
            modules_to_save=["embed_tokens", "lm_head"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)

    model.to(device)
    if not trainable:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

    cand_token_ids = [tokenizer.convert_tokens_to_ids(t) for t in cand_tokens]
    return GenRecModelBundle(
        model=model,
        tokenizer=tokenizer,
        cand_token_ids=cand_token_ids,
        num_candidates=num_candidates,
        device=device,
    )


def build_tiny_smoke_model(
    num_candidates: int = 12,
    device: Optional[torch.device] = None,
) -> GenRecModelBundle:
    """Build a tiny 2-layer Qwen2 model in RAM for fast, zero-download CPU verification."""
    dev = device or torch.device("cpu")
    tokenizer = SimpleCharTokenizer(num_candidates)
    qcfg = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    model = Qwen2ForCausalLM(qcfg).to(dev)
    cand_token_ids = [tokenizer.convert_tokens_to_ids(t) for t in tokenizer.cand_tokens]
    return GenRecModelBundle(
        model=model,
        tokenizer=tokenizer,
        cand_token_ids=cand_token_ids,
        num_candidates=num_candidates,
        device=dev,
    )


def save_genrec_checkpoint(bundle: GenRecModelBundle, save_dir: str | Path, extra_meta: Optional[Dict[str, Any]] = None) -> None:
    p = Path(save_dir)
    p.mkdir(parents=True, exist_ok=True)
    bundle.model.save_pretrained(p)
    bundle.tokenizer.save_pretrained(p)
    meta = {
        "num_candidates": bundle.num_candidates,
        "cand_token_ids": bundle.cand_token_ids,
        "is_peft": isinstance(bundle.model, PeftModel),
        **(extra_meta or {}),
    }
    (p / "genrec_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_genrec_checkpoint(
    cfg: Dict[str, Any],
    ckpt_dir: str | Path,
    device: torch.device,
    trainable: bool = True,
) -> GenRecModelBundle:
    p = Path(ckpt_dir)
    meta = json.loads((p / "genrec_meta.json").read_text(encoding="utf-8"))
    num_candidates = int(meta["num_candidates"])

    if (p / "simple_tokenizer.json").exists():
        tokenizer = SimpleCharTokenizer(num_candidates)
        model = Qwen2ForCausalLM.from_pretrained(p).to(device)
    else:
        dtype = _resolve_dtype(cfg["model"].get("dtype", "bfloat16"), device)
        tokenizer = AutoTokenizer.from_pretrained(p, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        if meta.get("is_peft", False):
            base = AutoModelForCausalLM.from_pretrained(
                cfg["model"]["model_name"],
                torch_dtype=dtype,
                trust_remote_code=True,
            )
            base.resize_token_embeddings(len(tokenizer))
            model = PeftModel.from_pretrained(base, p, is_trainable=trainable).to(device)
        else:
            model = AutoModelForCausalLM.from_pretrained(p, torch_dtype=dtype, trust_remote_code=True).to(device)

    if not trainable:
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)

    cand_token_ids = [int(x) for x in meta["cand_token_ids"]]
    return GenRecModelBundle(
        model=model,
        tokenizer=tokenizer,
        cand_token_ids=cand_token_ids,
        num_candidates=num_candidates,
        device=device,
    )


@torch.no_grad()
def constrained_rollout(
    bundle: GenRecModelBundle,
    prompt_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    list_len: int,
    temperature: float = 1.0,
    greedy: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate K strictly duplicate-free candidate slots using KV cache & step-wise masking.

    Args:
        prompt_ids: [B, P] left-padded prompt token IDs.
        attention_mask: [B, P] attention mask.
        list_len: K items to generate.
        temperature: sampling temperature (ignored when greedy=True).
        greedy: if True, argmax decoding (deterministic serving); else categorical sampling (RL rollout).

    Returns:
        chosen_slots: [B, K] candidate slot indices in [0, M-1]
        chosen_log_probs: [B, K] log pi(a_t | s, a_{<t}) under the constrained distribution
        step_entropies: [B, K] policy entropy H(pi(. | s, a_{<t})) at each step
    """
    model = bundle.model
    was_training = model.training
    model.eval()

    bsz = prompt_ids.size(0)
    device = prompt_ids.device
    cand_ids_t = torch.tensor(bundle.cand_token_ids, dtype=torch.long, device=device)
    num_cands = len(bundle.cand_token_ids)

    picked_mask = torch.zeros((bsz, num_cands), dtype=torch.bool, device=device)
    chosen_slots = torch.zeros((bsz, list_len), dtype=torch.long, device=device)
    chosen_log_probs = torch.zeros((bsz, list_len), dtype=torch.float32, device=device)
    step_entropies = torch.zeros((bsz, list_len), dtype=torch.float32, device=device)

    cur_ids = prompt_ids
    cur_mask = attention_mask
    past_key_values = None

    for step in range(list_len):
        outputs = model(
            input_ids=cur_ids,
            attention_mask=cur_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = outputs.past_key_values
        # Logits over the M candidate index tokens: [B, M]
        cand_logits = outputs.logits[:, -1, :].index_select(dim=-1, index=cand_ids_t).float()
        cand_logits = cand_logits.masked_fill(picked_mask, -1e9)

        if greedy:
            log_probs = F.log_softmax(cand_logits, dim=-1)
            slots = cand_logits.argmax(dim=-1)
        else:
            scaled = cand_logits / max(temperature, 1e-4)
            log_probs = F.log_softmax(scaled, dim=-1)
            probs = log_probs.exp()
            slots = torch.multinomial(probs, num_samples=1).squeeze(-1)

        probs_clean = log_probs.exp()
        # Safe entropy (0 * log(0) = 0)
        ent = -(probs_clean * log_probs.clamp(min=-30.0)).sum(dim=-1)

        chosen_slots[:, step] = slots
        chosen_log_probs[:, step] = log_probs.gather(dim=-1, index=slots.unsqueeze(-1)).squeeze(-1)
        step_entropies[:, step] = ent

        # Mark picked slots illegal for all subsequent steps
        picked_mask.scatter_(dim=1, index=slots.unsqueeze(-1), value=True)

        next_tokens = cand_ids_t[slots].unsqueeze(-1)
        cur_ids = next_tokens
        cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=cur_mask.dtype, device=device)], dim=1)

    if was_training:
        model.train()

    return chosen_slots, chosen_log_probs, step_entropies
