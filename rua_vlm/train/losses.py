"""Distillation losses on target tokens.

`forward_kl_topk` (default, as in 2612.03077): for each target position, KL(p_T || p_S) over the
teacher's top-k tokens, optionally with the teacher's top-k mass renormalised to 1, clipped per
token at `clip`. It only needs the teacher's cached top-k, which is what makes Semi-OPD cheap.

`reverse_kl_sampled` (Thinking Machines-style OPD): per-token advantage log p_T(y) - log p_S(y) on
the sampled token y, as a policy-gradient loss. Kept for the optional ablation.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def forward_kl_topk(student_logits: torch.Tensor, topk_ids: torch.Tensor, topk_logps: torch.Tensor,
                    mask: torch.Tensor, *, clip: float = 10.0, renormalize: bool = True) -> tuple[torch.Tensor, dict]:
    """student_logits [N, V], topk_ids/topk_logps [N, k] (teacher), mask [N] (1 = scored token)."""
    s_logp = F.log_softmax(student_logits.float(), dim=-1).gather(-1, topk_ids.long())
    t_logp = topk_logps.float()
    if renormalize:
        t_logp = t_logp - torch.logsumexp(t_logp, dim=-1, keepdim=True)
    t_p = t_logp.exp()
    per_token = (t_p * (t_logp - s_logp)).sum(-1)
    clipped = per_token.clamp(max=clip)
    m = mask.float()
    denom = m.sum().clamp(min=1.0)
    loss = (clipped * m).sum() / denom
    stats = {
        "kl": float((per_token.detach() * m).sum() / denom),
        "clipped_frac": float(((per_token.detach() > clip).float() * m).sum() / denom),
        "teacher_mass_topk": float((topk_logps.float().exp().sum(-1) * m).sum() / denom),
    }
    return loss, stats


def reverse_kl_sampled(student_logits: torch.Tensor, token_ids: torch.Tensor, teacher_token_logp: torch.Tensor,
                       mask: torch.Tensor, *, clip: float = 10.0) -> tuple[torch.Tensor, dict]:
    """student_logits [N, V], token_ids [N] (sampled), teacher_token_logp [N]."""
    s_logp = F.log_softmax(student_logits.float(), dim=-1).gather(-1, token_ids.long()[:, None])[:, 0]
    advantage = (teacher_token_logp.float() - s_logp.detach()).clamp(-clip, clip)
    m = mask.float()
    denom = m.sum().clamp(min=1.0)
    loss = -(advantage * s_logp * m).sum() / denom
    return loss, {"reverse_kl": float((-advantage * m).sum() / denom)}


def topk_overlap(student_logits: torch.Tensor, topk_ids: torch.Tensor, mask: torch.Tensor) -> float:
    """Mean fraction of the teacher's top-k that is also in the student's top-k (per token)."""
    k = topk_ids.shape[-1]
    s_top = student_logits.topk(k, dim=-1).indices
    hits = (s_top[:, :, None] == topk_ids[:, None, :].long()).any(-1).float().sum(-1) / k
    m = mask.float()
    return float((hits * m).sum() / m.sum().clamp(min=1.0))
