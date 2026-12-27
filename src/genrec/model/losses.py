"""核心 SFT 与 Listwise 强化学习（RL）损失函数实现。

【写给推荐算法工程师的 1 分钟速读】
1. Stage 1（SFT 监督微调）的 3 个 Loss 在干嘛？
   - L_NTP（标准自回归交叉熵）：要求第 t 步必须精准猜中标准答案里的第 t 个视频。
     缺陷：候选池有 30 个视频，如果用户都很喜欢 A 和 B，模型先排 B 再排 A 其实也很好，纯 NTP 会狠罚它。
   - L_Set（顺序无关集合 Loss）：只要模型在第 t 步把概率质量分配给「剩下的任意一个真实正样本」，就给奖励！
     数学上：-log( sum_{c in S_t} p_t(c) )，能显著缓解候选多、顺序不唯一导致的难收敛问题。
   - L_Rank_KL（老师打分蒸馏）：让 LLM 第 0 步对全部 M 个候选的概率分布，去对齐精排 Teacher 的打分分布，
     把传统精排模型对负样本/次优样本的细粒度排序区分度“教”给 LLM。

2. Stage 2（Listwise RL 策略梯度）的 3 项 Loss 在干嘛？
   - PPO 策略梯度（含 DAPO Clip-Higher 非对称裁剪）：
     给某条列表打完分后，如果它比同组平均更好（优势 A > 0），就拉高这条列表每一步的选中概率；
     反之（A < 0）就压低概率。Clip 用来限制单步步子别迈太大（防止一次更新把模型训崩）。
   - Reverse-KL 正则（Schulman k3 无偏估计）：
     拿“冻结的 SFT 老模型”当拴狗绳，防止 RL 为了刷多样性/新颖度彻底把相关性学歪（Reward Hacking）。
   - 熵奖励（Entropy Bonus）：
     鼓励模型在训练前期保持一定“试探性”（概率别过早塌缩成 100% 死选同一条列表）。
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
    """计算 Stage 1 拆解后的三元 SFT Loss：w_ntp * L_NTP + w_set * L_Set + w_rank_kl * L_Rank_KL。

    参数说明：
        cand_logits   : [B, K, M] 每个解码步 t 对 M 个候选槽位的打分（已选过的候选已被 Mask 成 -1e9）
        target_slots  : [B, K]    标准答案的候选槽位编号（前 num_positives 个是真实正样本，后面是凑长度的负样本）
        teacher_scores: [B, M]    精排 Pointwise Teacher 对全部 M 个候选的打分
        num_positives : [B]       每条样本里真实正样本的数量（严格只对前 num_positives 步算 NTP/Set Loss！）
    """
    bsz, list_len, _ = cand_logits.shape
    device = cand_logits.device
    # 在 M 个合法候选上做 log_softmax，得到每一步选中每个候选的对数概率 log p_t(c)
    log_probs = F.log_softmax(cand_logits.float(), dim=-1)  # [B, K, M]

    # 1 & 2. 严格只在真实正样本位置（t < pos_cnt）上算 L_NTP 和 L_Set
    # 关键防坑：如果某用户未来窗口里只有 2 个正样本（而列表长度 K=6），第 3~6 坑是用随机负样本凑数的，
    # 绝对不能逼模型去背“第 3 坑必须选某个随机负样本”！
    ntp_losses = []
    set_losses = []
    for b in range(bsz):
        pos_cnt = int(min(max(num_positives[b].item(), 1), list_len))
        for t in range(pos_cnt):
            # L_NTP：只看“标准答案第 t 坑那唯一一个视频”的负对数概率 -log p_t(y_t)
            ntp_losses.append(-log_probs[b, t, target_slots[b, t]])

            # L_Set：把“所有还没被选走的真实正样本”组成集合 S_t = target_slots[b, t:pos_cnt]
            # 数学恒等式：log( sum_{c in S_t} p_t(c) ) == logsumexp( log p_t(c) )
            # 举例：还剩 A、B 两个正样本，模型给 A 概率 0.4、给 B 概率 0.5：
            #   - 纯 NTP 只认 A：loss = -log(0.4) = 0.92（惩罚很重）
            #   - Set Loss 认 A+B 总和 0.9：loss = -log(0.9) = 0.11（认为模型很懂用户！）
            rem_slots = target_slots[b, t:pos_cnt]
            log_mass = torch.logsumexp(log_probs[b, t, rem_slots], dim=0)
            set_losses.append(-log_mass)

    loss_ntp = torch.stack(ntp_losses).mean()
    loss_set = torch.stack(set_losses).mean()

    # 3. Teacher Rank-KL 蒸馏（在第 0 步对全部 M 个候选做分布对齐）
    # 先对每个样本的 teacher_scores 做组内 Z-score 标准化，确保跨不同 Teacher 分数量纲时分布锐度一致；
    # 温度 t_temp 越大，分布越平滑；乘以 t_temp^2 是知识蒸馏标准缩放，保证梯度量级不随温度变化
    t_temp = max(float(kl_temperature), 1e-4)
    t_raw = teacher_scores.to(device).float()
    t_std = t_raw.std(dim=-1, unbiased=False, keepdim=True)
    t_norm = torch.where(
        t_std > 1e-6,
        (t_raw - t_raw.mean(dim=-1, keepdim=True)) / (t_std + 1e-6),
        torch.zeros_like(t_raw),
    )
    teacher_probs = F.softmax(t_norm / t_temp, dim=-1)  # [B, M]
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
    """计算 Stage 2 Listwise RL 策略损失（PPO 非对称 Clip-Higher + Schulman k3 KL + 熵奖励）。

    参数说明（N = 本批有效 Rollout 总条数，K = 每条列表长度）：
        new_log_probs : [N, K] 当前正在更新的策略模型，对这批已采样列表每一步算出的对数概率（带梯度）
        old_log_probs : [N, K] 当初采样生成这批列表时的旧策略对数概率（常数，不反传梯度）
        ref_log_probs : [N, K] 冻结的 SFT 初始模型对这批列表的对数概率（用来算 KL 防跑偏，不反传梯度）
        advantages    : [N]    每条列表的相对优势 A_k（>0 说明排得比同组平均好，<0 说明排得差）
        step_entropies: [N, K] 当前模型在每一步预测分布上的信息熵（越高说明探索越充分）
    """
    # Step 1: 计算重要性采样比 ratio = pi_new(a_t | s) / pi_old(a_t | s)
    # 在对数空间相减再 exp 数值更稳；clamp([-10, 10]) 防止极端情况下 exp 溢出成 inf
    # 直觉：第 1 轮 PPO 内部更新时 pi_new == pi_old，ratio 恒为 1.0；
    #       第 2 轮更新时参数已经变过一次，ratio 会偏离 1.0（比如变成 1.15 或 0.85），下面裁剪就会生效！
    log_ratio = (new_log_probs - old_log_probs.detach()).clamp(min=-10.0, max=10.0)
    ratio = log_ratio.exp()  # [N, K]

    # Step 2: PPO 非对称裁剪目标（DAPO Clip-Higher）
    # adv 扩展为 [N, 1]，表示整条列表的功劳（或惩罚）同时分摊给列表里的每一步选择
    adv = advantages.detach().unsqueeze(-1)  # [N, 1]
    surr1 = ratio * adv
    # 经典 PPO 是对称裁剪 [0.8, 1.2]；DAPO 的 Clip-Higher 把上限放宽到 1.28（[0.8, 1.28]）：
    # 允许原本概率偏低、但突然试出一套极佳画风的冷门好列表，被拉升的幅度更大一点，缓解探索不足！
    surr2 = ratio.clamp(1.0 - clip_low, 1.0 + clip_high) * adv
    # 因为优化器是“最小化 Loss”，而 RL 想“最大化 ratio * adv”，所以前面加负号；
    # 取 minimum 是 PPO 悲观下界：一旦 ratio 跨出裁剪区间，梯度自动归零，刹车防训崩！
    pg_per_token = -torch.minimum(surr1, surr2)  # [N, K]

    # Step 3: KL 散度惩罚（Schulman k3 无偏估计器）
    # 为什么不用简单的 log_new - log_ref？因为单样本 log_new - log_ref 可能为负，方差大；
    # 而公式 r = log_ref - log_new 时，exp(r) - r - 1 恒 >= 0（因为 e^x >= 1 + x），方差更低且永不为负！
    ref_diff = (ref_log_probs.detach() - new_log_probs).clamp(min=-10.0, max=10.0)
    kl_per_token = ref_diff.exp() - ref_diff - 1.0

    # 本任务列表长度固定为 K，直接对所有步取平均即可
    pg_loss = pg_per_token.mean()
    kl_loss = kl_per_token.mean()
    ent_mean = step_entropies.mean()

    # 总损失 = 策略梯度损失 + KL 防跑偏惩罚 - 熵奖励（注意减号：最小化 -ent 等价于鼓励熵别塌缩到 0）
    total_loss = pg_loss + kl_coef * kl_loss - entropy_coef * ent_mean

    with torch.no_grad():
        # 监控有多少比例的动作触发了 PPO 裁剪（正常范围一般在 0.01 ~ 0.15，长期过高说明学习率太大）
        clip_frac = ((ratio < 1.0 - clip_low) | (ratio > 1.0 + clip_high)).float().mean().item()

    metrics = {
        "rl_loss": float(total_loss.detach().item()),
        "pg_loss": float(pg_loss.detach().item()),
        "kl_div": float(kl_loss.detach().item()),
        "entropy": float(ent_mean.detach().item()),
        "clip_frac": float(clip_frac),
    }
    return total_loss, metrics
