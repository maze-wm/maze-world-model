"""Two heads for the same task.

Regression head: predicts 64 distances as numbers (MSE).
Distribution head: predicts 64 x 32 logits over distance bins (cross-entropy).

Regression is smoother when its own predictions are fed back (rollout).
Distribution is sharper and more accurate on a single step.
"""
import torch
import torch.nn as nn

from dynamics import RAYS

BINS = 32


class WorldModel(nn.Module):
    """Regression head: (depth, action, angle) -> next depth."""

    def __init__(self, d: int = 256):
        super().__init__()
        self.act = nn.Embedding(4, 32)
        self.net = nn.Sequential(
            nn.Linear(RAYS + 32 + 2, d), nn.GELU(),
            nn.Linear(d, d), nn.GELU(),
            nn.Linear(d, d), nn.GELU(),
            nn.Linear(d, RAYS),
        )

    def forward(self, depth, action, ang):
        a = self.act(action)
        s = torch.stack([torch.sin(ang), torch.cos(ang)], dim=1)
        return torch.sigmoid(self.net(torch.cat([depth, a, s], dim=1)))


class WorldModelCls(nn.Module):
    """Distribution head: (depth, action, angle) -> 64 x BINS logits."""

    def __init__(self, d: int = 384, bins: int = BINS):
        super().__init__()
        self.bins = bins
        self.act = nn.Embedding(4, 32)
        self.net = nn.Sequential(
            nn.Linear(RAYS + 32 + 2, d), nn.GELU(),
            nn.Linear(d, d), nn.GELU(),
            nn.Linear(d, d), nn.GELU(),
            nn.Linear(d, RAYS * bins),
        )

    def forward(self, depth, action, ang):
        a = self.act(action)
        s = torch.stack([torch.sin(ang), torch.cos(ang)], dim=1)
        h = self.net(torch.cat([depth, a, s], dim=1))
        return h.view(-1, RAYS, self.bins)


def to_bins(depth):
    return (depth.clamp(0, 1) * (BINS - 1)).round().long()


def expectation(logits):
    """Softmax-weighted mean bin, in [0, 1]."""
    p = torch.softmax(logits, dim=-1)
    centres = torch.arange(logits.shape[-1], device=logits.device).float() / (logits.shape[-1] - 1)
    return (p * centres).sum(-1)
