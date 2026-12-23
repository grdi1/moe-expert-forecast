"""The trainable forecaster (PyTorch). Same computation as forecaster.py, for a batch of decisions."""
import math

import torch
import torch.nn as nn

from .history import N_EMA, N_PAIR_FEATURES, USE_HALF_LIVES
from .ranges import N_RANGES, RANGE_LEN


class ForecastNet(nn.Module):
    def __init__(self, n_layers=48, n_expert=512, ctx_dim=2560, embed_dim=64, width=64, topic_half_lives=(4, 32, 256),
                 half_life_range=(0.5, 4096.0)):
        super().__init__()
        self.config = dict(n_layers=n_layers, n_expert=n_expert, ctx_dim=ctx_dim, embed_dim=embed_dim, width=width,
                           topic_half_lives=tuple(topic_half_lives), half_life_range=tuple(half_life_range))
        self.n_expert, self.half_life_range = n_expert, half_life_range
        n_pairs, n_own, n_shared = n_layers * n_expert, N_PAIR_FEATURES + N_RANGES, len(topic_half_lives) + 2
        self.mlp = nn.Sequential(nn.Linear(n_own + n_shared, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                                 nn.Linear(width, N_RANGES))
        self.E = nn.Parameter(torch.randn(n_pairs, embed_dim) / math.sqrt(embed_dim))
        self.b = nn.Parameter(torch.zeros(n_pairs, N_RANGES))
        self.U = nn.Parameter(torch.empty(N_RANGES, ctx_dim, embed_dim))
        nn.init.xavier_uniform_(self.U.view(N_RANGES * ctx_dim, embed_dim))
        self.theta = nn.Parameter(torch.log(torch.tensor(USE_HALF_LIVES)).repeat(n_layers, 1))   # log half-lives
        self.film_c1 = nn.Linear(ctx_dim, width)
        self.film_c2 = nn.Linear(width, 2 * width)
        with torch.no_grad():                         # the later additions start switched off
            self.mlp[0].weight[:, n_own:].zero_()
            self.film_c2.weight.zero_()
            self.film_c2.bias.zero_()
        self.register_buffer("range_len", torch.tensor(RANGE_LEN, dtype=torch.float32), persistent=False)

    def pair_alpha(self):
        """Moving-average steps [n_pairs, 5] from the learned half-lives of each layer."""
        half_life = torch.exp(self.theta).clamp(*self.half_life_range)
        return (1.0 - 0.5 ** (1.0 / half_life)).repeat_interleave(self.n_expert, dim=0)

    def forward(self, h, context, shared, ema_grad=None):
        """h [B, P, 9], context [B, C], shared [B, 5] -> logits [B, P, 4].

        ema_grad [B, P, 5] is d(ema)/d(alpha), which the data path tracks beside the averages. It lets the loss reach
        the half-lives although the averages themselves are computed without gradients.
        """
        if ema_grad is not None:
            alpha = self.pair_alpha()
            h = torch.cat([h[..., :N_EMA] + ema_grad * (alpha - alpha.detach()), h[..., N_EMA:]], -1)
        directions = torch.einsum("bc,rcd->brd", context, self.U)
        scores = torch.einsum("brd,pd->brp", directions, self.E).permute(0, 2, 1)
        x = torch.cat([h, scores, shared[:, None, :].expand(-1, h.shape[1], -1)], -1)
        scale, shift = self.film_c2(torch.relu(self.film_c1(context))).chunk(2, -1)
        x = torch.relu((1.0 + scale[:, None]) * self.mlp[0](x) + shift[:, None])
        return self.mlp[4](self.mlp[3](self.mlp[2](x))) + scores + self.b


def range_losses(logits, target, valid):
    """Binary cross-entropy against the used share of each range. Returns (sum [4], count [4]) over valid entries."""
    bce = nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    valid = valid.to(bce.dtype)
    return (bce * valid[:, None, :]).sum((0, 1)), valid.sum(0) * logits.shape[1]
