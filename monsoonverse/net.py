"""VAYU stepper: a small, strictly local ConvNeXt that advances India's weather by one day.

a_{t+1} = lambda * a_t + source(a_{t-2}, a_{t-1}, a_t, climatology of t+1, static maps, season)

- Works on standardized anomalies, so "do nothing" relaxes toward climatology (no drift, no blur into a flat field).
- Every block has one 3x3 depthwise convolution and only per-cell operations (1x1 convs, per-cell channel norm),
  so one step moves information at most `blocks` cells (4 cells ~ 440 km/day). Shocks cannot teleport.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

N_STATE = 6
N_IN = 3 * N_STATE + N_STATE + 4 + 2      # 3 anomaly frames + target-day climatology + static/position + season


class ChannelNorm(nn.Module):
    """LayerNorm over channels at each grid cell independently (no spatial statistics, keeps the step local)."""

    def __init__(self, c: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c))
        self.bias = nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        x = (x - mu) / torch.sqrt(var + self.eps)
        return x * self.weight[:, None, None] + self.bias[:, None, None]


class Block(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, padding=1, groups=c, padding_mode="replicate")
        self.norm = ChannelNorm(c)
        self.pw1 = nn.Conv2d(c, 4 * c, 1)
        self.pw2 = nn.Conv2d(4 * c, c, 1)
        self.gamma = nn.Parameter(torch.full((c, 1, 1), 1e-2))

    def forward(self, x):
        return x + self.gamma * self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))


class VayuNet(nn.Module):
    def __init__(self, static4: torch.Tensor, width: int = 96, blocks: int = 4, lam_init: float = 0.9):
        super().__init__()
        self.register_buffer("static", static4.float())                     # [4, H, W]
        self.stem = nn.Conv2d(N_IN, width, 1)
        self.blocks = nn.ModuleList([Block(width) for _ in range(blocks)])
        self.head = nn.Conv2d(width, N_STATE, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        self.rain = nn.Conv2d(width, 1, 1)
        self.lam_logit = nn.Parameter(torch.full((N_STATE,), math.log(lam_init / (1 - lam_init))))

    def step(self, a3: torch.Tensor, climn: torch.Tensor, sc: torch.Tensor):
        """a3 [B,18,H,W] anomalies of days t-2, t-1, t; climn [B,6,H,W] normalized climatology of day t+1;
        sc [B,2] season of day t+1.  Returns (anomaly of day t+1 [B,6,H,W], heavy-rain logit [B,H,W])."""
        b, _, h, w = a3.shape
        x = torch.cat([a3, climn, self.static.expand(b, -1, -1, -1), sc[:, :, None, None].expand(b, 2, h, w)], 1)
        z = self.stem(x)
        for blk in self.blocks:
            z = blk(z)
        lam = torch.sigmoid(self.lam_logit)[None, :, None, None]
        a_next = lam * a3[:, 2 * N_STATE:] + self.head(z)
        return a_next.clamp(-6.0, 6.0), self.rain(z)[:, 0]

    def rollout(self, a3, climn_seq, sc_seq):
        """climn_seq [B,K,6,H,W], sc_seq [B,K,2] -> anomalies [B,K,6,H,W], logits [B,K,H,W]."""
        outs, logits = [], []
        for k in range(climn_seq.shape[1]):
            a_next, lg = self.step(a3, climn_seq[:, k], sc_seq[:, k])
            outs.append(a_next); logits.append(lg)
            a3 = torch.cat([a3[:, N_STATE:], a_next], 1)
        return torch.stack(outs, 1), torch.stack(logits, 1)


def static_features(lsm, orog, lat, lon) -> torch.Tensor:
    """[4,H,W]: land-sea mask, orography (km/2), normalized latitude and longitude."""
    la = torch.as_tensor(lat, dtype=torch.float32)[:, None].expand(len(lat), len(lon))
    lo = torch.as_tensor(lon, dtype=torch.float32)[None, :].expand(len(lat), len(lon))
    return torch.stack([torch.as_tensor(lsm, dtype=torch.float32), torch.as_tensor(orog, dtype=torch.float32) / 2000.0,
                        (la - 22.0) / 9.2, (lo - 83.0) / 10.4])
