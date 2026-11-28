"""Binary endpointing specialization of Qwen-Audio-Jev v2 equations 23--32.
No clipped PPO/GRPO substitution. Detached importance weights and influence advantage.
"""
import torch
from torch.nn import functional as F

def rlcd_loss(logits, labels, *, M=32, epsilon=0.05, generator=None, actions=None, details=False, reduction='mean'):
    assert M >= 3 and 0 <= epsilon < 1
    z = logits
    y = labels.to(z.device).long()
    log_policy = torch.stack([F.logsigmoid(-z), F.logsigmoid(z)], dim=-1)
    with torch.no_grad():
        policy = log_policy.exp()
        behavior = (1 - epsilon) * policy + epsilon / 2
        if actions is None:
            actions = torch.multinomial(behavior, M, replacement=True, generator=generator)
        assert actions.shape == (len(z), M)
        w = policy.gather(1, actions) / behavior.gather(1, actions)
        correct = (actions == y[:, None]).to(z.dtype)
        class_sum = torch.zeros_like(policy).scatter_add_(1, actions, w)
        class_sq = torch.zeros_like(policy).scatter_add_(1, actions, w.square())
        same_others = class_sum.gather(1, actions) - w
        all_pairs = (class_sum.square() - class_sq).sum(1, keepdim=True)
        target_sum = (w * correct).sum(1, keepdim=True)
        influence = 2 * correct - 2 * same_others / (M - 1)
        pair_without_r = all_pairs - 2 * w * same_others
        baseline = 2 * (target_sum - w * correct) / (M - 1) - 2 * pair_without_r / ((M - 1) * (M - 2))
        advantage = influence - baseline
        reward = 2 * target_sum.squeeze(1) / M - 1 - all_pairs.squeeze(1) / (M * (M - 1))
    per_question = -(w * advantage * log_policy.gather(1, actions)).mean(1)
    loss = per_question.mean() if reduction == 'mean' else per_question
    if details:
        return (loss, dict(actions=actions, w=w, advantage=advantage, reward=reward, analytic_brier=2 * (policy[:, 1] - y).square()))
    return loss
