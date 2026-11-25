"""Shared MinAtar Q-network (Young & Tian, 2019) used by ALL agents (owner: Nikitha).

Conv(16, 3x3, stride 1) -> [LayerNorm] -> ReLU -> FC 128 -> [LayerNorm] -> ReLU -> FC |A|
Initialization (default vs. sparse) is applied from outside via src/components/sparse_init.py.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(self, in_channels: int, num_actions: int, hidden: int = 128, layer_norm: bool = True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 16, kernel_size=3, stride=1)
        conv_out = 16 * 8 * 8
        self.fc = nn.Linear(conv_out, hidden)
        self.head = nn.Linear(hidden, num_actions)
        self.ln1 = nn.LayerNorm(conv_out) if layer_norm else nn.Identity()
        self.ln2 = nn.LayerNorm(hidden) if layer_norm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x).flatten(1)
        x = torch.relu(self.ln1(x))
        x = torch.relu(self.ln2(self.fc(x)))
        return self.head(x)
