"""Learnable bounded score nonlinearity (LSL) used by Paper 2 (opt-in only).

Design (feedback 03, B1):
* The score acts in **signal units**: ``x_tilde = med + s * g((x - med) / s)`` with a per-window,
  per-channel robust location/scale, so every downstream stream (deep path AND statistical stream)
  sees the bounded signal ``|x_tilde - med| <= s * max|g|``.
* Initialisation (``init_k``, default 3): ``g(u) = u / (1 + (u/k)^4)`` - near-identity on the bulk
  (deviation <= 1.2 % for |u| <= 1), bounded and redescending in the tails. Monte-Carlo efficacy
  E[g']^2/E[g^2] in MAD units (feedback 03 note): Gaussian 0.976, SaS a=1.8 0.923, a=1.5 0.834,
  a=1.0 0.703, Student-t3 0.798; the near-identity init (b ~ 2e-9) gives 1.001 / 0.442 / 0.130 /
  0.019 / 0.434, i.e. almost no robustness. ``init_k=None`` keeps that near-identity init (used for
  the structural "equals its partner at initialisation" tests).
* Robust scale with an impulse-proof floor: ``s = max(1.4826 MAD, q90(|x - med|) / 10, eps)``.
  The q90 floor only matters when MAD collapses (sparse / quantised maps, e.g. post-ReLU hidden
  features): q90 of |x - med| is not driven by rare impulses (they occupy < 10 % of samples).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

MAD_TO_SIGMA = 1.4826


def robust_location_scale(x: torch.Tensor, eps: float = 1e-6, q_floor: float = 0.9,
                          q_div: float = 10.0):
    """Median and floored MAD scale along the last axis (float32). Returns (med, s)."""
    xf = x.float()
    L = xf.shape[-1]
    med = xf.median(dim=-1, keepdim=True).values
    dev = (xf - med).abs()
    mad = dev.median(dim=-1, keepdim=True).values
    k = min(L, max(1, int(round(q_floor * L))))
    q = dev.kthvalue(k, dim=-1, keepdim=True).values
    s = torch.maximum(MAD_TO_SIGMA * mad, q / q_div).clamp_min(eps)
    return med, s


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
    """Per-window/channel robustly normalised odd rational score transform.

    signal_units=True (default, Paper-2 protocol): returns ``med + s * g(u)``.
    signal_units=False: returns the dimensionless ``g(u)`` (kept for unit tests / analysis).
    """
    def __init__(self, channels: int, form: str = "rational", deriv_channel: bool = False,
                 bounded: bool = True, per_channel: bool = True, signal_units: bool = True,
                 init_k: float | None = 3.0):
        super().__init__()
        if form not in ("rational", "mixture"):
            raise ValueError("score.form must be rational|mixture")
        self.form = form
        self.deriv_channel = bool(deriv_channel)
        self.bounded = bool(bounded)
        self.signal_units = bool(signal_units)
        k = int(channels) if per_channel else 1
        self.loga0 = nn.Parameter(torch.zeros(k))
        self.a1 = nn.Parameter(torch.zeros(k))
        self.rb1 = nn.Parameter(torch.full((k,), -20.0))
        if bounded and init_k is not None:
            if float(init_k) <= 0:
                raise ValueError("score.init_k must be > 0")
            rb2 = math.log(math.expm1(float(init_k) ** -4))     # softplus^-1(1/k^4)
        else:
            rb2 = -20.0 if bounded else -1e4
        self.rb2 = nn.Parameter(torch.full((k,), rb2))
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
        """Returns y (same channels as x). If ``deriv_channel`` or ``return_deriv``: (y, g'(u))."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            med, s = robust_location_scale(xf)
            u = (xf - med) / s
            coeff = self._coeff()
            g = self._apply_form(u, coeff)
            y = med + s * g if self.signal_units else g
            if not (self.deriv_channel or return_deriv):
                return y
            with torch.enable_grad():
                uq = u.detach().requires_grad_(True)
                gq = self._apply_form(uq, coeff)
                deriv = torch.autograd.grad(gq.sum(), uq, create_graph=self.training, retain_graph=True)[0]
            return y, deriv


class ScoreModelWrapper(nn.Module):
    """Architecture-agnostic signal-unit LSL front-end for baseline backbones."""
    def __init__(self, backbone: nn.Module, channels: int, score_cfg: dict):
        super().__init__()
        if bool(score_cfg.get("deriv_channel", False)):
            raise ValueError("deriv_channel is supported for phyq_paper only")
        self.backbone = backbone
        self.whitener = LearnableWhitening(channels) if bool(score_cfg.get("whiten", False)) else None
        self.score = LearnableScore(channels, form=str(score_cfg.get("form", "rational")),
                                    bounded=bool(score_cfg.get("bounded", True)), signal_units=True,
                                    init_k=score_cfg.get("init_k", 3.0))

    @property
    def aux_loss(self):                      # forwarded for the trainer (e.g. ClassBD physics terms)
        return getattr(self.backbone, "aux_loss", None)

    def forward(self, x):
        if self.whitener is not None:
            x = self.whitener(x)
        return self.backbone(self.score(x))
