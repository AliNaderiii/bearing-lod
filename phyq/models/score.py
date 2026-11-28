"""Learnable bounded score nonlinearity used by Paper 2 (opt-in only)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnableWhitening(nn.Module):
    """Trainable channel-wise FIR initialized to the identity impulse."""
    def __init__(self, channels: int, taps: int = 9):
        super().__init__()
        self.taps = int(taps)
        if self.taps % 2 != 1:
            raise ValueError("whitening FIR taps must be odd")
        self.weight = nn.Parameter(torch.zeros(channels, 1, self.taps))
        with torch.no_grad():
            self.weight[:, 0, self.taps // 2] = 1.0

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.conv1d(x.float(), self.weight.float(), padding=self.taps // 2, groups=x.shape[1])


class LearnableScore(nn.Module):
    """Per-window/channel MAD-normalized odd rational score transform."""
    def __init__(self, channels: int, form: str = "rational", deriv_channel: bool = False,
                 bounded: bool = True, per_channel: bool = True):
        super().__init__()
        if form not in ("rational", "mixture"):
            raise ValueError("score.form must be rational|mixture")
        self.form = form
        self.deriv_channel = bool(deriv_channel)
        self.bounded = bool(bounded)
        k = int(channels) if per_channel else 1
        self.loga0 = nn.Parameter(torch.zeros(k))
        self.a1 = nn.Parameter(torch.zeros(k))
        self.rb1 = nn.Parameter(torch.full((k,), -20.0))
        self.rb2 = nn.Parameter(torch.full((k,), -20.0 if bounded else -1e4))
        if form == "mixture":
            self.mix_logits = nn.Parameter(torch.tensor([8.0, -8.0, -8.0]))

    def _coeff(self):
        a0 = self.loga0.exp().view(1, -1, 1)
        a1 = self.a1.view(1, -1, 1)
        b1 = F.softplus(self.rb1).view(1, -1, 1)
        b2 = F.softplus(self.rb2).view(1, -1, 1) if self.bounded else torch.zeros_like(b1)
        return a0, a1, b1, b2

    @staticmethod
    def _rational(u, a0, a1, b1, b2):
        small = u.abs() <= 1.0
        us = torch.where(small, u, torch.zeros_like(u))
        u2 = us.square()
        y_small = us * (a0 + a1 * u2) / (1.0 + b1 * u2 + b2 * u2.square())
        inv = torch.where(small, torch.ones_like(u), u.abs().clamp_min(1.0).reciprocal())
        inv2 = inv.square()
        y_large = u.sign() * (a0 * inv.pow(3) + a1 * inv) / (inv.pow(4) + b1 * inv2 + b2).clamp_min(1e-30)
        return torch.where(small, y_small, y_large)

    def _apply_form(self, u, coeff):
        a0, a1, b1, b2 = coeff
        y = self._rational(u, a0, a1, b1, b2)
        if self.form == "mixture":
            w = self.mix_logits.softmax(0)
            small = u.abs() <= 1.0
            inv = torch.where(small, torch.ones_like(u), u.abs().clamp_min(1.0).reciprocal())
            us = torch.where(small, u, torch.zeros_like(u))
            basis_small = 2 * us / (1 + us.square())
            basis_large = 2 * u.sign() * inv / (1 + inv.square())
            basis = torch.where(small, basis_small, basis_large)
            y = w[0] * y + w[1] * torch.tanh(u) + w[2] * basis
        return y

    def forward(self, x: torch.Tensor, return_deriv: bool = False):
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            med = xf.median(dim=-1, keepdim=True).values
            scale = 1.4826 * (xf - med).abs().median(dim=-1, keepdim=True).values + 1e-6
            u = (xf - med) / scale
            y = self._apply_form(u, self._coeff())
            deriv = None
            if self.deriv_channel or return_deriv:
                with torch.enable_grad():
                    uq = u.detach().requires_grad_(True)
                    gq = self._apply_form(uq, self._coeff())
                    deriv = torch.autograd.grad(gq.sum(), uq, create_graph=self.training, retain_graph=True)[0]
                if self.deriv_channel:
                    y = torch.cat([y, deriv], dim=1)
            return (y, deriv) if return_deriv else y


class ScoreModelWrapper(nn.Module):
    """Architecture-agnostic LSL front-end for baseline backbones."""
    def __init__(self, backbone: nn.Module, channels: int, score_cfg: dict):
        super().__init__()
        self.backbone = backbone
        self.whitener = LearnableWhitening(channels) if bool(score_cfg.get("whiten", False)) else None
        self.score = LearnableScore(channels, form=str(score_cfg.get("form", "rational")),
                                    deriv_channel=bool(score_cfg.get("deriv_channel", False)),
                                    bounded=bool(score_cfg.get("bounded", True)))

    def forward(self, x):
        if self.whitener is not None:
            x = self.whitener(x)
        return self.backbone(self.score(x))
