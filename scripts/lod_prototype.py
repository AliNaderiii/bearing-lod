#!/usr/bin/env python
"""Paper-2 PROTOTYPE (not part of paper 1): non-Gaussian noise generators, G-SNR scaling, a learnable
score layer (LSL) and a detector-level pilot on the PhyQ-Bearing simulator.

Place in PhyQ-Bearing/scripts/ (it imports phyq.sim and scripts/sim_mechanism.py) or run from anywhere
with PHYQ_ROOT=<path to PhyQ-Bearing>.

    python lod_prototype.py pilot   [--n 100]   -> detector-level AUC / prominence table (no training)
    python lod_prototype.py selftest             -> checks of the generators and of the LSL module

Theory being tested (see AGENT_PROMPT_Paper2_EN.md, Theorem 1):
    LO statistic for a weak zero-mean random signal (covariance R) in i.i.d. noise with pdf f:
        T(x) = g(x)^T R g(x) - sum_i R_ii g'(x_i),   g = -f'/f applied sample-wise,
    i.e. score nonlinearity FIRST, then the band-pass/square-law chain (R = sum_k lam_k v_k v_k^T).
    Gaussian noise -> g(x) = x/sigma^2 linear, g' constant -> plain band-pass square law (energy detector).
So the comparison is   "g -> band-pass -> square"   versus   "band-pass -> square" (PhyQ/EQC detector law)
and versus the clipped / log square laws of paper 1 (applied AFTER the band-pass filter).
"""
from __future__ import annotations

import argparse
import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(os.environ.get("PHYQ_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))

EULER_GAMMA = 0.5772156649015329
C_G = math.exp(EULER_GAMMA)          # ~1.78, constant of the geometric SNR (Gonzalez et al., IEEE TSP 2006)


# ============================================================================ noise generators (numpy)
def sas_cms(shape, alpha: float, rng: np.random.Generator) -> np.ndarray:
    """Standard symmetric alpha-stable samples (beta=0, scale 1) by Chambers-Mallows-Stuck (JASA 1976).
    alpha=2 gives N(0, 2); alpha=1 gives standard Cauchy."""
    V = rng.uniform(-np.pi / 2, np.pi / 2, size=shape)
    W = rng.exponential(1.0, size=shape)
    if abs(alpha - 1.0) < 1e-9:
        return np.tan(V)
    return (np.sin(alpha * V) / np.cos(V) ** (1.0 / alpha)
            * (np.cos(V - alpha * V) / W) ** ((1.0 - alpha) / alpha))


def class_a(shape, A: float, Gamma: float, rng: np.random.Generator) -> np.ndarray:
    """Middleton Class-A noise with unit total power: Poisson(A)-indexed Gaussian mixture,
    var_m = (m/A + Gamma)/(1 + Gamma). Small A = more impulsive; Gamma = Gaussian/impulsive power ratio."""
    m = rng.poisson(A, size=shape)
    var = (m / A + Gamma) / (1.0 + Gamma)
    return rng.standard_normal(shape) * np.sqrt(var)


def bernoulli_gauss(shape, rng, p=0.01, floor=0.3, amp=10.0):
    """The impulsive TEST noise of paper 1 (phyq/data/noise.py, kind='impulsive')."""
    return floor * rng.standard_normal(shape) + (rng.random(shape) < p) * rng.standard_normal(shape) * amp


def geometric_power(n: np.ndarray, axis=-1) -> np.ndarray:
    """S0 = exp(E log|n|) (zero-order statistics)."""
    return np.exp(np.mean(np.log(np.abs(n) + 1e-300), axis=axis, keepdims=True))


def to_unit_gpower(n: np.ndarray) -> np.ndarray:
    """Scale so that 2*C_g*S0^2 = 1, i.e. 'Gaussian-equivalent unit power': for Gaussian noise this equals
    the ordinary unit-power normalisation in expectation, so G-SNR == SNR for Gaussian noise."""
    return n / np.sqrt(2.0 * C_G) / geometric_power(n)


def to_unit_power(n: np.ndarray) -> np.ndarray:
    return n / np.sqrt(np.mean(n ** 2, axis=-1, keepdims=True))


def add_noise_np(x, kind, snr_db, rng, convention="gsnr", **kw):
    """x: (..., L). Relative SNR per window. convention: 'power' (paper 1) or 'gsnr' (needed for alpha<2)."""
    shape = x.shape
    if kind == "gaussian":
        n = rng.standard_normal(shape)
    elif kind == "sas":
        n = sas_cms(shape, kw.get("alpha", 1.5), rng)
    elif kind == "class_a":
        n = class_a(shape, kw.get("A", 0.1), kw.get("Gamma", 0.01), rng)
    elif kind == "bg":
        n = bernoulli_gauss(shape, rng)
    else:
        raise ValueError(kind)
    n = to_unit_gpower(n) if convention == "gsnr" else to_unit_power(n)
    p = np.mean(x ** 2, axis=-1, keepdims=True)
    return x + n * np.sqrt(p / 10 ** (snr_db / 10))


# ============================================================================ fixed score functions g(u)
def robust_scale(x, axis=-1):
    med = np.median(x, axis=axis, keepdims=True)
    return 1.4826 * np.median(np.abs(x - med), axis=axis, keepdims=True) + 1e-12


SCORES = {   # g(u) for u = x / robust scale; constants are NOT tuned (pilot only)
    "identity (Gaussian LO)": lambda u: u,
    "Huber k=1.5": lambda u: np.clip(u, -1.5, 1.5),
    "Cauchy g=2u/(1+u^2)": lambda u: 2 * u / (1 + u ** 2),
    "sign (Laplace LO)": np.sign,
}


# ============================================================================ learnable score layer (torch)
def make_lsl():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class LearnableScore(nn.Module):
        """Point-wise learnable score nonlinearity g_theta, applied per channel BEFORE the first (quadratic)
        convolution.  u = x / s, s = 1.4826*MAD_t(x) (per window and channel, detached).
            g(u) = s_out * u * (a0 + a1 u^2) / (1 + b1 u^2 + b2 u^4),   b1, b2 >= 0 (softplus), a0 > 0
        * init a1 = b1 = b2 = 0  ->  g(u) = u  ->  the network is EXACTLY the original (square-law) model.
        * a1 = 0, b1 > 0, b2 = 0  -> Cauchy / Student-t-like LO score (redescending, bounded).
        * b2 > 0                   -> bounded for every a1 (degree 3 over degree 4): finite output for any input,
                                      which removes the overflow mechanism of nested square laws (paper 1).
        Odd by construction (symmetric noise). Optional output of g'(u) for the diagonal LO term."""

        def __init__(self, channels: int, per_channel: bool = True, bounded: bool = True):
            super().__init__()
            k = channels if per_channel else 1
            self.loga0 = nn.Parameter(torch.zeros(k))
            self.a1 = nn.Parameter(torch.zeros(k))
            init_b = -20.0                       # softplus(-20) ~ 2e-9 ~ 0  -> identity at init
            self.rb1 = nn.Parameter(torch.full((k,), init_b))
            self.rb2 = nn.Parameter(torch.full((k,), init_b if bounded else -1e4))
            self.bounded = bounded

        def coeffs(self):
            a0 = self.loga0.exp().view(1, -1, 1)
            a1 = self.a1.view(1, -1, 1)
            b1 = F.softplus(self.rb1).view(1, -1, 1)
            b2 = F.softplus(self.rb2).view(1, -1, 1) if self.bounded else torch.zeros_like(b1)
            return a0, a1, b1, b2

        def forward(self, x, return_deriv: bool = False):
            with torch.no_grad():
                med = x.median(dim=-1, keepdim=True).values
                s = 1.4826 * (x - med).abs().median(dim=-1, keepdim=True).values + 1e-6
            u = x / s
            a0, a1, b1, b2 = self.coeffs()
            u2 = u * u
            num = u * (a0 + a1 * u2)
            den = 1.0 + b1 * u2 + b2 * u2 * u2
            g = num / den
            if not return_deriv:
                return g
            dnum = a0 + 3 * a1 * u2
            dden = 2 * b1 * u + 4 * b2 * u2 * u
            dg = (dnum * den - num * dden) / den ** 2
            return g, dg

    return LearnableScore


# ============================================================================ pilot (detector level, no training)
def _sm():
    spec = importlib.util.spec_from_file_location("sim_mechanism", ROOT / "scripts" / "sim_mechanism.py")
    sm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sm)
    return sm


def auc(pos, neg):
    allv = np.concatenate([pos, neg])
    r = allv.argsort().argsort() + 1.0
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def pilot(n: int, seed: int = 31, noise_seed: int = 1000):
    from scipy.signal import firwin, lfilter
    from phyq.sim.bearing_sim import SimConfig, simulate_one
    sm = _sm()
    rng = np.random.default_rng(seed)
    data = {}
    for c in ("normal", "outer", "inner", "ball"):
        xs, ff = [], None
        for _ in range(n):
            x, info = simulate_one(c, rng, SimConfig(), rpm=1797.0, return_info=True)
            xs.append(x)
            ff = info.get("f_fault")
        data[c] = (np.stack(xs).astype(np.float64), ff)
    h = firwin(15, [2400, 4200], pass_zero=False, fs=sm.FS)
    s2 = lambda y: np.median(y ** 2, -1, keepdims=True) / 0.4549 + 1e-12
    pipelines = {
        "square law (EQC / paper 1)": lambda x: lfilter(h, 1, x, axis=-1) ** 2,
        "clipped square (paper-1 RC)": lambda x: (lambda y: np.minimum(y ** 2, 9 * s2(y)))(lfilter(h, 1, x, axis=-1)),
        "log square": lambda x: (lambda y: np.log1p(y ** 2 / s2(y)))(lfilter(h, 1, x, axis=-1)),
        "ReLU (linear law)": lambda x: np.maximum(lfilter(h, 1, x, axis=-1), 0),
    }
    for name, g in SCORES.items():
        if name.startswith("identity"):
            continue
        pipelines[f"LO: {name} -> BP -> square"] = (
            lambda x, g=g: lfilter(h, 1, g(x / robust_scale(x)), axis=-1) ** 2)
    settings = [("gaussian", {}, "power"), ("bg", {}, "power"),
                ("sas", {"alpha": 1.8}, "gsnr"), ("sas", {"alpha": 1.5}, "gsnr"),
                ("sas", {"alpha": 1.0}, "gsnr"), ("class_a", {"A": 0.1, "Gamma": 0.01}, "power")]
    print(f"{'noise':28s} {'SNR':>4s} | " + " | ".join(f"{k[:26]:26s}" for k in pipelines))
    rows = []
    for kind, kw, conv in settings:
        for snr in (0, -6):
            nrng = np.random.default_rng(noise_seed + snr)
            noisy = {c: add_noise_np(data[c][0], kind, snr, nrng, conv, **kw) for c in data}
            res = []
            for pname, P in pipelines.items():
                gn = P(noisy["normal"])
                aucs = []
                for c in ("outer", "inner", "ball"):
                    pf = sm.fault_prominence(P(noisy[c]), sm.FS, data[c][1])
                    pn = sm.fault_prominence(gn, sm.FS, data[c][1])
                    aucs.append(auc(pf, pn))
                res.append(np.mean(aucs))
                rows.append({"noise": kind, **kw, "conv": conv, "snr": snr, "pipeline": pname, "auc": round(float(np.mean(aucs)), 3)})
            tag = f"{kind} {kw if kw else ''} [{conv}]"
            print(f"{tag[:28]:28s} {snr:4d} | " + " | ".join(f"{v:26.3f}" for v in res), flush=True)
    return rows


def selftest():
    rng = np.random.default_rng(0)
    g = sas_cms((200000,), 2.0, rng)
    assert abs(g.var() - 2.0) < 0.05, g.var()               # alpha=2 -> N(0,2)
    c = sas_cms((200000,), 1.0, rng)
    assert abs(np.median(np.abs(c)) - 1.0) < 0.02          # standard Cauchy: median |X| = 1
    n = rng.standard_normal((50, 4096))
    r = (to_unit_gpower(n) ** 2).mean()
    assert abs(r - 1.0) < 0.03, r                          # G-SNR == SNR for Gaussian noise
    a = class_a((400000,), 0.1, 0.01, rng)
    assert abs(a.var() - 1.0) < 0.05, a.var()
    try:
        import torch
        LSL = make_lsl()
        m = LSL(1)
        x = torch.randn(4, 1, 2048) * 3
        y = m(x)
        s = 1.4826 * (x - x.median(-1, keepdim=True).values).abs().median(-1, keepdim=True).values
        assert torch.allclose(y, x / (s + 1e-6), atol=1e-3)    # identity at init (up to robust scale)
        m.rb2.data.fill_(0.0)
        y = m(x * 1e6)
        assert torch.isfinite(y).all() and y.abs().max() < 10   # bounded
        g, dg = m(x, return_deriv=True)
        assert g.shape == dg.shape
        print("torch LSL: ok")
    except ImportError:
        print("torch not installed: LSL test skipped")
    print("selftest: ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pilot", "selftest"])
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=31, help="signal/simulator RNG seed")
    ap.add_argument("--noise-seed", type=int, default=1000, help="independent base seed for noise realizations")
    a = ap.parse_args()
    if a.cmd == "selftest":
        selftest()
    else:
        import json
        rows = pilot(a.n, seed=a.seed, noise_seed=a.noise_seed)
        out = ROOT / "results" / "lod_pilot"
        out.mkdir(parents=True, exist_ok=True)
        payload = {"n_per_class": a.n, "seed": a.seed, "noise_seed": a.noise_seed, "rows": rows}
        (out / "pilot_detector_auc.json").write_text(json.dumps(payload, indent=2))
        print("->", out / "pilot_detector_auc.json")
