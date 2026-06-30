"""PyTorch port of the official Drifting Models loss (JAX original:
DriftingModel/drifting/drift_loss.py, Deng et al., arXiv:2602.04770).

Weighted negatives enter the target-axis logits before the single joint
softmax, matching OPDrift_v1.4.tex App. "漂移场数值规范"; the rest of the
normalization stack stays aligned with the original Drifting Models loss.
"""

import torch
import torch.nn.functional as F


def cdist(x, y, eps=1e-8):
    # [B, N, D] x [B, M, D] -> [B, N, M]
    sq = (
        (x * x).sum(-1)[:, :, None]
        + (y * y).sum(-1)[:, None, :]
        - 2 * torch.einsum("bnd,bmd->bnm", x, y)
    )
    return torch.sqrt(torch.clamp(sq, min=eps))


def drift_loss(
    gen,
    fixed_pos,
    fixed_neg=None,
    weight_gen=None,
    weight_pos=None,
    weight_neg=None,
    R_list=(0.02, 0.05, 0.2),
):
    """gen [B,M,d] (requires grad), fixed_pos [B,K,d], fixed_neg [B,Kn,d].

    Returns (loss [B], info dict). Gradient flows only through `gen`."""
    eps = 1e-8
    B, C_g, S = gen.shape

    if fixed_neg is None:
        fixed_neg = gen.new_zeros((B, 0, S))
    C_n = fixed_neg.shape[1]

    if weight_gen is None:
        weight_gen = gen.new_ones((B, C_g))
    if weight_pos is None:
        weight_pos = gen.new_ones((B, fixed_pos.shape[1]))
    if weight_neg is None:
        weight_neg = gen.new_ones((B, C_n))

    old_gen = gen.detach()
    targets = torch.cat([old_gen, fixed_neg.detach(), fixed_pos.detach()], dim=1)
    targets_w = torch.cat([weight_gen, weight_neg, weight_pos], dim=1).detach()

    info = {}
    with torch.no_grad():
        dist = cdist(old_gen, targets)
        weighted_dist = dist * targets_w[:, None, :]
        scale = weighted_dist.mean() / targets_w.mean()
        info["scale"] = scale

        scale_inputs = torch.clamp(scale / (S ** 0.5), min=1e-3)
        old_gen_scaled = old_gen / scale_inputs
        targets_scaled = targets / scale_inputs

        dist_normed = dist / torch.clamp(scale, min=1e-3)

        mask_val = 100.0
        diag_mask = torch.eye(C_g, device=gen.device, dtype=gen.dtype)
        block_mask = F.pad(diag_mask, (0, C_n + fixed_pos.shape[1]))[None]
        dist_normed = dist_normed + block_mask * mask_val

        force_across_R = torch.zeros_like(old_gen_scaled)

        for R in R_list:
            logits = -dist_normed / R
            weighted_logits = logits + torch.log(torch.clamp(targets_w[:, None, :], min=eps))

            affinity = torch.softmax(weighted_logits, dim=-1)
            aff_transpose = torch.softmax(logits, dim=-2)
            affinity = torch.sqrt(torch.clamp(affinity * aff_transpose, min=1e-6))

            split_idx = C_g + C_n
            aff_neg = affinity[:, :, :split_idx]
            aff_pos = affinity[:, :, split_idx:]

            sum_pos = aff_pos.sum(-1, keepdim=True)
            r_coeff_neg = -aff_neg * sum_pos
            sum_neg = aff_neg.sum(-1, keepdim=True)
            r_coeff_pos = aff_pos * sum_neg

            R_coeff = torch.cat([r_coeff_neg, r_coeff_pos], dim=2)

            total_force_R = torch.einsum("biy,byx->bix", R_coeff, targets_scaled)
            total_coeffs = R_coeff.sum(-1)
            total_force_R = total_force_R - total_coeffs[..., None] * old_gen_scaled
            f_norm_val = (total_force_R ** 2).mean()

            info[f"loss_{R}"] = f_norm_val

            force_scale = torch.sqrt(torch.clamp(f_norm_val, min=1e-8))
            force_across_R = force_across_R + total_force_R / force_scale

        goal_scaled = old_gen_scaled + force_across_R

    gen_scaled = gen / scale_inputs
    loss = ((gen_scaled - goal_scaled) ** 2).mean(dim=(-1, -2))
    return loss, info
