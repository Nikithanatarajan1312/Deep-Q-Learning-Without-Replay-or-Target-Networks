"""Sparse initialization (Elsayed et al., 2024, "SparseInit").

For every Linear / Conv2d layer:
  1. weights ~ U(-1/sqrt(fan_in), +1/sqrt(fan_in))      (LeCun-style uniform)
  2. for each output unit, a random `sparsity` fraction of its incoming weights is set to 0
  3. biases = 0
For a conv layer, fan_in = in_channels * kh * kw, and a "unit" is one output channel.
LayerNorm parameters are left at their defaults (gain 1, bias 0).

Interface: sparse_init_(model, sparsity=0.9) -> None   (in-place)
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


@torch.no_grad()
def sparse_init_tensor_(weight: torch.Tensor, sparsity: float) -> None:
    """Sparse-initialize one weight tensor of shape (out, in) or (out, in, kh, kw), in place."""
    assert weight.dim() in (2, 4), f"expected Linear or Conv2d weight, got shape {tuple(weight.shape)}"
    assert 0.0 <= sparsity < 1.0, "sparsity must be in [0, 1)"
    fan_out = weight.shape[0]
    fan_in = weight[0].numel()
    bound = 1.0 / math.sqrt(fan_in)
    weight.uniform_(-bound, bound)

    num_zeros = int(math.ceil(sparsity * fan_in))
    if num_zeros == 0:
        return
    flat = weight.view(fan_out, fan_in)  # shares storage with `weight`
    # independent random subset of inputs per output unit
    zero_idx = torch.rand(fan_out, fan_in, device=weight.device).argsort(dim=1)[:, :num_zeros]
    flat.scatter_(1, zero_idx, 0.0)


@torch.no_grad()
def sparse_init_(model: nn.Module, sparsity: float = 0.9) -> None:
    """Apply sparse init to every Linear and Conv2d layer in `model` (in place)."""
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            sparse_init_tensor_(m.weight, sparsity)
            if m.bias is not None:
                m.bias.zero_()
