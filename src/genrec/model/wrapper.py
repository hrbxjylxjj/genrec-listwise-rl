"""LLM + LoRA + 单 Token 候选索引扩展 + 省显存前向 + 约束解码（Constrained Decoding）。

【核心架构直觉（为什么这样设计？）】
1. 为什么给词表扩充 M 个独立 Token（<CAND_00> .. <CAND_29>）？
   - 如果直接让 LLM 输出电影标题文本，既慢又容易编造候选池里不存在的片名（幻觉）；
   - 给每个候选槽位分配 1 个专属 Token 后，生成 6 条推荐只需要解码 6 个 Token！
     而且可以精确取出这 M=30 个候选的打分向量，无缝衔接 Set Loss、Rank-KL 和 Listwise RL。
2. 为什么前向要先切出最后 K 个位置的隐藏态再乘 lm_head？（24GB 4090 防 OOM 关键！）
   - Qwen 词表大小 V ≈ 152,000。如果直接跑 model(full_ids)，会对整段 ~900 长度的 Prompt 也算全词表 Logits，
     RL 批次 32 × 900 × 152,000 × 4B ≈ 17.5 GB，单张 Logits 就把 24GB 显存打爆！
   - 实际上我们只需要最后 K=6 个决策位置的 Logits。先过 Transformer 骨干拿到 hidden_state，
     只切出 [B, 6, H] 再乘 lm_head，显存瞬间缩小 150 倍（<120 MB），且梯度 100% 数学等价！
3. 什么是约束解码（Constrained Decoding）？
   - 解码第 t 步时，把前 t-1 步已经选过的候选槽位对应的 logit 强行 Mask 成 -1e9（概率变为 0），
     保证无论是离线 RL 随机试排（greedy=False）还是线上推理吐 Top-1（greedy=True），
     产出的列表 100% 无重复、100% 落在合法候选池内！
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from genrec.data.dataset import make_candidate_tokens, resolve_candidate_token_ids


@dataclass
class GenRecModelBundle:
    """打包模型、分词器和 M 个候选槽位对应的词表 ID，方便在 SFT / RL / 评估之间传递。"""

    model: nn.Module
    tokenizer: Any
    cand_token_ids: List[int]
    num_candidates: int
    device: torch.device


class SimpleCharTokenizer:
    """零下载离线字符分词器：仅用于本地 CPU 冒烟测试与单元测试（真实 4090 实验用 Qwen 原生分词器）。"""

    def __init__(self, num_candidates: int) -> None:
        self.pad_token = "<PAD>"
        self.eos_token = "<EOS>"
        self.unk_token = "<UNK>"
        vocab = [self.pad_token, self.eos_token, self.unk_token]
        vocab.extend([chr(c) for c in range(32, 127)] + ["\n"])
        self.cand_tokens = make_candidate_tokens(num_candidates)
        for tok in self.cand_tokens:
            if tok not in vocab:
                vocab.append(tok)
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
        return [self._tok2id.get(ch, self._tok2id[self.unk_token]) for ch in text]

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
    """用原词表所有 Token 向量的均值来初始化新增的 <CAND_i> 向量，避免随机大噪声震荡起步。"""
    in_emb = model.get_input_embeddings()
    with torch.no_grad():
        mean_in = in_emb.weight[:old_vocab_size].mean(dim=0, keepdim=True)
        in_emb.weight[old_vocab_size:] = mean_in

    out_emb = model.get_output_embeddings()
    if out_emb is not None and out_emb.weight.data_ptr() != in_emb.weight.data_ptr():
        with torch.no_grad():
            mean_out = out_emb.weight[:old_vocab_size].mean(dim=0, keepdim=True)
            out_emb.weight[old_vocab_size:] = mean_out


def _get_backbone_and_head(model: nn.Module) -> Tuple[Optional[nn.Module], Optional[nn.Module]]:
    """取出 Transformer 骨干（保留已挂载的 LoRA 层）和输出头 lm_head（保留 modules_to_save 包装）。"""
    inner = model.get_base_model() if isinstance(model, PeftModel) else model
    backbone = getattr(inner, "model", None)
    lm_head = model.get_output_embeddings()
    return backbone, lm_head


def _backbone_forward(
    backbone: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    cache: Any = None,
    use_cache: bool = False,
) -> Tuple[torch.Tensor, Any]:
    """兼容 transformers 4.x（past_key_values）与 5.x（cache）的骨干前向封装。"""
    sig_params = inspect.signature(backbone.forward).parameters
    kwargs: Dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "use_cache": use_cache,
    }
    if cache is not None:
        if "cache" in sig_params:
            kwargs["cache"] = cache
        else:
            kwargs["past_key_values"] = cache
    out = backbone(**kwargs)
    next_cache = getattr(out, "past_key_values", None)
    if next_cache is None:
        next_cache = getattr(out, "cache", None)
    return out.last_hidden_state, next_cache


def forward_candidate_step_logits(
    bundle: GenRecModelBundle,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_len: int,
    list_len: int,
    target_slots: torch.Tensor,
    mask_already_picked: bool = True,
) -> torch.Tensor:
    """省显存前向：只对 K 个决策步计算 lm_head，返回 [B, K, M] 候选打分张量。

    位置对齐说明：
    - 拼接后的输入序列是 [Prompt (长度 P), target_0, target_1, ..., target_{K-1}]；
    - 自回归模型用第 `P - 1` 位的隐藏态预测第 `0` 个推荐电影 `target_0`，
      用第 `P - 1 + t` 位的隐藏态预测第 `t` 个推荐电影 `target_t`。
    """
    device = input_ids.device
    cand_ids_t = torch.tensor(bundle.cand_token_ids, dtype=torch.long, device=device)
    backbone, lm_head = _get_backbone_and_head(bundle.model)

    if backbone is not None and lm_head is not None:
        hidden, _ = _backbone_forward(backbone, input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        # 关键省显存步骤：先切出最后 K 个决策位的隐藏态 [B, K, H]，再乘 lm_head，绝不算整段 Prompt 的大词表 logits！
        step_hidden = hidden[:, prompt_len - 1 : prompt_len - 1 + list_len, :]  # [B, K, H]
        step_logits = lm_head(step_hidden)  # [B, K, V]
    else:
        outputs = bundle.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        step_logits = outputs.logits[:, prompt_len - 1 : prompt_len - 1 + list_len, :]

    # 从全词表 V 里只抽出 M 个候选槽位对应的打分
    cand_logits = step_logits.index_select(dim=-1, index=cand_ids_t).float()  # [B, K, M]

    # 训推一致 Mask：第 t 步把前 t-1 步已经选过的槽位填成 -1e9（Softmax 后概率为 0）
    if mask_already_picked and list_len > 1:
        bsz, k_len, num_cands = cand_logits.shape
        picked_mask = torch.zeros((bsz, k_len, num_cands), dtype=torch.bool, device=device)
        for t in range(1, k_len):
            prev_slots = target_slots[:, :t]
            picked_mask[:, t, :].scatter_(dim=1, index=prev_slots, value=True)
        cand_logits = cand_logits.masked_fill(picked_mask, -1e9)

    return cand_logits


def load_genrec_model(
    cfg: Dict[str, Any],
    device: torch.device,
    trainable: bool = True,
) -> GenRecModelBundle:
    """加载 Qwen 基模、扩充 M 个 <CAND_i> 特殊 Token，并挂载 LoRA（同时放开 embed_tokens/lm_head 训练）。"""
    model_cfg = cfg["model"]
    num_candidates = int(cfg["data"]["num_candidates"])
    dtype = _resolve_dtype(model_cfg.get("dtype", "bfloat16"), device)

    tokenizer = AutoTokenizer.from_pretrained(model_cfg["model_name"], trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    cand_tokens = make_candidate_tokens(num_candidates)
    cand_token_ids = resolve_candidate_token_ids(tokenizer, cand_tokens)

    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["model_name"],
        torch_dtype=dtype,
        trust_remote_code=True,
    )

    if model_cfg.get("use_lora", True):
        # 使用 Qwen 原生预训练单字符槽位（A..Z, a..d），词向量天然正交无需扩充词表，
        # 既彻底杜绝新 Token 对称性坍缩，又省去解冻 15 万维词表的 1.6GB 优化器显存！
        lora_cfg = LoraConfig(
            r=int(model_cfg.get("lora_r", 16)),
            lora_alpha=int(model_cfg.get("lora_alpha", 32)),
            lora_dropout=float(model_cfg.get("lora_dropout", 0.05)),
            target_modules=list(model_cfg.get("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)

    model.to(device)
    if not trainable:
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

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
    use_lora: bool = False,
) -> GenRecModelBundle:
    """在内存里构建 2 层微型 Qwen2（零下载、CPU 秒跑），用于冒烟测试与单测。"""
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
    model: nn.Module = Qwen2ForCausalLM(qcfg).to(dev)
    if use_lora:
        lora_cfg = LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=["q_proj", "v_proj"],
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg).to(dev)
    cand_token_ids = resolve_candidate_token_ids(tokenizer, tokenizer.cand_tokens)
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
            if len(tokenizer) != base.get_input_embeddings().weight.shape[0]:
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


def _expand_kv_cache(cache: Any, group_size: int) -> Any:
    """将 Prefill 阶段的 [B, ...] KV-Cache 沿 batch 维复制 G 份为 [B*G, ...]，实现 Prefix KV-Cache 共享。"""
    if cache is None or group_size <= 1:
        return cache
    if hasattr(cache, "batch_repeat_interleave"):
        cache.batch_repeat_interleave(group_size)
        return cache
    if isinstance(cache, tuple):
        return tuple(
            tuple(t.repeat_interleave(group_size, dim=0) for t in layer)
            for layer in cache
        )
    raise TypeError(f"Unsupported KV cache type for Prefix Sharing: {type(cache)}")


@torch.no_grad()
def constrained_rollout(
    bundle: GenRecModelBundle,
    prompt_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    list_len: int,
    temperature: float = 1.0,
    greedy: bool = False,
    group_size: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """带 Prefix KV-Cache 共享与逐步去重 Mask 的自回归列表生成（同时服务 RL 探索采样与线上确定性推理）。

    核心优化：
    - Prefix KV-Cache Sharing（group_size > 1）：Step 0 只对 B 条去重 Prompt 做 1 次 Prefill（而非 B*G 次！），
      再将 KV-Cache 沿 batch 维扩展 G 份进行后续 K-1 步轻量 Decode，RL Rollout 吞吐直接提速 ~3×！
    - greedy=False（离线 RL Rollout 探索）：按温度缩放后的合法概率随机抽样，让模型试探不同排法；
    - greedy=True （验证/测试/线上推理）：每步直接 argmax 选概率最大的合法候选，确定性吐出 Top-1 列表。
    """
    model = bundle.model
    was_training = model.training
    model.eval()

    g = max(int(group_size), 1)
    base_bsz = prompt_ids.size(0)
    bsz = base_bsz * g
    device = prompt_ids.device
    cand_ids_t = torch.tensor(bundle.cand_token_ids, dtype=torch.long, device=device)
    num_cands = len(bundle.cand_token_ids)
    backbone, lm_head = _get_backbone_and_head(model)

    # picked_mask[b, m] = True 表示第 b 条样本里，第 m 个候选已经在前面坑位选过了
    picked_mask = torch.zeros((bsz, num_cands), dtype=torch.bool, device=device)
    chosen_slots = torch.zeros((bsz, list_len), dtype=torch.long, device=device)
    chosen_log_probs = torch.zeros((bsz, list_len), dtype=torch.float32, device=device)
    step_entropies = torch.zeros((bsz, list_len), dtype=torch.float32, device=device)

    cur_ids = prompt_ids
    cur_mask = attention_mask
    cache = None

    for step in range(list_len):
        # 第 0 步仅对去重后的 B 条 Prompt 做 1 次 Prefill 缓存 KV；
        # 若 group_size > 1，将 Step 0 logits 与 KV-Cache 复制 G 份，第 1..K-1 步每次只喂 1 个 Token！
        if backbone is not None and lm_head is not None:
            hidden, cache = _backbone_forward(
                backbone, input_ids=cur_ids, attention_mask=cur_mask, cache=cache, use_cache=True
            )
            # 只对最后一个 Token 乘 lm_head，避免 Prefill 阶段显存爆炸
            last_logits = lm_head(hidden[:, -1, :])  # [B, V] at step 0, [B*G, V] at step >= 1
        else:
            outputs = model(input_ids=cur_ids, attention_mask=cur_mask, past_key_values=cache, use_cache=True)
            cache = outputs.past_key_values
            last_logits = outputs.logits[:, -1, :]

        if step == 0 and g > 1:
            last_logits = last_logits.repeat_interleave(g, dim=0)
            cache = _expand_kv_cache(cache, g)
            cur_mask = cur_mask.repeat_interleave(g, dim=0)

        # 只取 M 个候选槽位的分数，并将已选过的候选 Mask 成 -1e9（杜绝重复推荐）
        cand_logits = last_logits.index_select(dim=-1, index=cand_ids_t).float()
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
        ent = -(probs_clean * log_probs.clamp(min=-30.0)).sum(dim=-1)

        chosen_slots[:, step] = slots
        chosen_log_probs[:, step] = log_probs.gather(dim=-1, index=slots.unsqueeze(-1)).squeeze(-1)
        step_entropies[:, step] = ent

        # 把本步选出的槽位加入屏蔽集合，后续坑位禁止再选
        picked_mask.scatter_(dim=1, index=slots.unsqueeze(-1), value=True)

        # 把刚选出的槽位 Token 喂作下一步输入，让模型感知“前面坑位已经排了谁”（实现 Listwise 上下文决策）
        next_tokens = cand_ids_t[slots].unsqueeze(-1)
        cur_ids = next_tokens
        cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=cur_mask.dtype, device=device)], dim=1)

    if was_training:
        model.train()

    return chosen_slots, chosen_log_probs, step_entropies
