"""多目标组内优势估计器（Advantage Estimator）：标准 GRPO vs 解耦 GDPO。

【零 RL 基础 30 秒看懂“优势 Advantage”和 GRPO vs GDPO】
1. 什么是 Advantage（优势 A_g）？
   - 在 RL 里不能直接拿原始得分 R_g 当梯度权重：比如所有排法得分都在 0.80~0.90（全是正数），
     如果直接拿 0.80 当权重，模型会把“最差的那条 0.80 列表”也往上拉！
   - 组内相对优势（Group Relative Advantage）的做法非常直觉：
     对同一个用户一次试排 G=8 条列表，算出这 8 条的平均分 mean 和标准差 std，做 Z-score 标准化：
         A_g = (R_g - mean) / std
     这样高于组平均的列表 A_g > 0（拉高生成概率），低于组平均的 A_g < 0（压低生成概率）！
     而且完全不需要额外训一个 Value 网络（Critic），省一半显存！

2. 为什么多目标场景下，标准 GRPO 会翻车、需要改成 GDPO？
   - 标准 GRPO（先加权合成一个总分，再统一做一次 Z-score）：
     假设相关性 r_rel 的组内波动 std=0.20，而稀疏长尾目标 r_nov 的组内波动只有 std=0.005（差 40 倍）。
     加权合在一起后，总分的波动几乎 100% 由 r_rel 决定，r_nov 的梯度信号被彻底淹没！
   - 解耦 GDPO（先对每个目标各自独立做 Z-score，再按权重加权求和）：
         A_{g,m} = (r_{g,m} - mean_m) / (std_m + eps)   # 把每个目标都拉到均值0、标准差1的同一量纲！
         A_g     = sum_m w_m * A_{g,m}                 # 再按业务权重汇总
     这样相关性超常 1 个标准差是 +1.0，长尾新颖度超常 1 个标准差也是 +1.0，量纲差瞬间抹平！

3. 什么是 Dynamic Sampling（来自 DAPO 论文）？
   - 如果某用户的 G=8 条试排结果得分一模一样（std == 0），所有 A_g 全是 0，反传算完梯度也是 0，白费算力。
   - 用 active_mask 把这种“零区分度组”直接屏蔽跳过，只对有区分度的样本更新！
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
    """对一批 B 个请求、每个请求 G 条 Rollout 列表计算组内优势。

    参数说明：
        reward_dict     : 字典，如 {"relevance": [B, G], "diversity": [B, G], "novelty": [B, G]}
        weights         : 各目标的业务权重，如 {"relevance": 0.55, "diversity": 0.30, "novelty": 0.15}
        algorithm       : "grpo"（先加权再标准化）或 "gdpo"（先分目标各自标准化再加权）
        dynamic_sampling: True 时将组内得分无差异（方差≈0）的样本标记为无效（mask=0）

    返回：
        advantages : [B, G] 每条 Rollout 列表对应的优势标量（正=鼓励，负=压低）
        active_mask: [B]    哪些请求组有效（1.0=有区分度参与更新，0.0=全一样跳过）
    """
    obj_names = list(weights.keys())
    sample_t = reward_dict[obj_names[0]]
    bsz, g_size = sample_t.shape
    device = sample_t.device

    if algorithm == "grpo":
        # 【路线 1：标准 GRPO】先按权重拼成一个标量总分 total_r，再在 G 条列表内做一次统一标准化
        total_r = torch.zeros((bsz, g_size), dtype=torch.float32, device=device)
        for name in obj_names:
            total_r = total_r + float(weights[name]) * reward_dict[name].float()
        mean_r = total_r.mean(dim=-1, keepdim=True)
        std_r = total_r.std(dim=-1, unbiased=False, keepdim=True)
        adv = (total_r - mean_r) / (std_r + eps)
        # 如果某个请求 8 条列表总分完全相同（std <= 1e-5），则置 active=0 跳过
        active = (std_r.squeeze(-1) > 1e-5).float() if dynamic_sampling else torch.ones(bsz, device=device)
        adv = adv * active.unsqueeze(-1)
        return adv, active

    if algorithm == "gdpo":
        # 【路线 2：解耦 GDPO】每个目标先在 G 条列表内各自独立标准化，再按权重加和
        adv = torch.zeros((bsz, g_size), dtype=torch.float32, device=device)
        any_var = torch.zeros(bsz, dtype=torch.bool, device=device)
        for name in obj_names:
            r_m = reward_dict[name].float()
            mean_m = r_m.mean(dim=-1, keepdim=True)
            std_m = r_m.std(dim=-1, unbiased=False, keepdim=True)
            has_var = (std_m.squeeze(-1) > 1e-5)
            any_var = any_var | has_var
            # 关键细节：如果某个目标在 8 条里全一样（比如 8 条全都是热门片，novelty 全为 0），
            # std_m = 0，直接把这一项优势置 0，避免 (0 / eps) 产生浮点噪声
            norm_m = torch.where(
                std_m > 1e-5,
                (r_m - mean_m) / (std_m + eps),
                torch.zeros_like(r_m),
            )
            adv = adv + float(weights[name]) * norm_m

        # 只要至少有 1 个目标在组内存在区分度，这个请求组就有效
        active = any_var.float() if dynamic_sampling else torch.ones(bsz, device=device)
        adv = adv * active.unsqueeze(-1)
        return adv, active

    raise ValueError(f"Unknown RL algorithm '{algorithm}'. Choose 'grpo' or 'gdpo'.")
