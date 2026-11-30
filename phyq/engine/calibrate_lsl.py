"""R2 label-free deployment calibration of the LSL (preregistered H5).

Only the LearnableScore parameters move; the backbone (and the R1 LSL as reference) stay frozen.
Objective (PREREG section 2/H5):

    SW_2^2( F(g_theta(x_h + n)),  F_R1(x_h) )  +  lambda * || theta - theta_R1 ||^2

where F is the frozen backbone's penultimate representation (input of the final classifier), x_h are
healthy training-split windows (<= 2,000, calibration seed distinct from validation/test), n is the target
interference family at G-SNR drawn from the calibration grid, and SW is the sliced 2-Wasserstein distance
with fresh random projections at every step. Matching the marginal of g(x) alone is *not* used because it
has degenerate minimisers. No test windows and no labels other than the healthy-class membership of the
training split are used.
"""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from phyq.data.noise import add_noise

CAL_SEED = 424242                 # distinct from selection (777) and evaluation (12345) noise seeds
R2_DEFAULTS = dict(n_max=2000, steps=300, lr=5e-3, lam=0.1, n_proj=256, batch_size=64,
                   snrs=(0.0, -6.0, -10.0), mode="absolute", convention="gsnr")
HEALTHY_NAMES = ("normal", "healthy", "nc", "c0")


def healthy_class_index(class_names: Sequence[str]) -> int:
    for i, n in enumerate(class_names):
        if str(n).strip().lower() in HEALTHY_NAMES:
            return i
    raise ValueError(f"No healthy class among {list(class_names)}; pass it explicitly")


def score_parameters(model: nn.Module) -> Dict[str, nn.Parameter]:
    from phyq.models.score import LearnableScore
    out = {}
    for mname, mod in model.named_modules():
        if isinstance(mod, LearnableScore):
            for pname, p in mod.named_parameters(recurse=False):
                out[f"{mname}.{pname}" if mname else pname] = p
    if not out:
        raise ValueError("Model has no LearnableScore; R2 applies to LSL models only")
    return out


def _feature_module(model: nn.Module) -> nn.Module:
    """Module whose *input* is the penultimate representation."""
    m = getattr(model, "backbone", model)
    if hasattr(m, "classifier"):
        return m.classifier
    linears = [x for x in m.modules() if isinstance(x, nn.Linear)]
    if not linears:
        raise ValueError("Cannot locate the final classifier")
    return linears[-1]


class _Features:
    def __init__(self, model):
        self.buf = None
        self.h = _feature_module(model).register_forward_pre_hook(self._hook)

    def _hook(self, mod, inp):
        self.buf = inp[0]

    def __call__(self, model, x):
        model(x)
        return self.buf.float().flatten(1)

    def close(self):
        self.h.remove()


def sliced_w2(a: torch.Tensor, b: torch.Tensor, n_proj: int, gen: torch.Generator) -> torch.Tensor:
    """Sliced squared 2-Wasserstein distance between two equal-size point clouds (n, d)."""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {tuple(a.shape)} vs {tuple(b.shape)}")
    d = a.shape[1]
    theta = torch.randn(d, n_proj, generator=gen).to(a.device)
    theta = theta / theta.norm(dim=0, keepdim=True)
    pa, _ = torch.sort(a @ theta, dim=0)
    pb, _ = torch.sort(b @ theta, dim=0)
    return (pa - pb).pow(2).mean()


def healthy_windows(ds, healthy_label: int, n_max: int, seed: int = CAL_SEED) -> np.ndarray:
    idx = np.flatnonzero(np.asarray(ds.labels) == healthy_label)
    if idx.size == 0:
        raise ValueError("No healthy windows in the training split")
    if idx.size > n_max:
        idx = np.sort(np.random.RandomState(seed).choice(idx, n_max, replace=False))
    return np.stack([ds.get_window(int(i)) for i in idx], 0).astype(np.float32)


def calibrate_r2(model: nn.Module, x_healthy: np.ndarray, ref_power: torch.Tensor, family: str,
                 device: torch.device, seed: int = CAL_SEED, log_every: int = 50, **kw) -> Dict:
    """Calibrate the LSL in place. Returns a log; the model keeps the calibrated parameters."""
    p = {**R2_DEFAULTS, **kw}
    model.to(device).eval()                      # BN/dropout frozen: deployment-time adaptation only
    sp = score_parameters(model)
    for prm in model.parameters():
        prm.requires_grad_(False)
    for prm in sp.values():
        prm.requires_grad_(True)
    theta0 = {k: v.detach().clone() for k, v in sp.items()}
    feats = _Features(model)
    X = torch.from_numpy(x_healthy)
    n = X.shape[0]
    bs = min(int(p["batch_size"]), n)
    # Clean target: the R1 model (R1 LSL included) on clean healthy windows, computed once.
    with torch.no_grad():
        target = torch.cat([feats(model, X[i:i + 256].to(device)) for i in range(0, n, 256)], 0)
    # Diagnostic only (does not drive the fit): full-sample SW with fixed noise and fixed projections,
    # before and after calibration, so that a calibration which does not reduce the objective is visible.
    dgen = torch.Generator().manual_seed(seed + 1)
    d_snr = torch.tensor([float(s) for s in p["snrs"]])[torch.randint(len(p["snrs"]), (n,), generator=dgen)]
    x_diag = add_noise(X, d_snr, family, p["mode"], ref_power, gen=dgen, convention=p["convention"])
    theta_diag = torch.randn(target.shape[1], 1024, generator=dgen)
    theta_diag = (theta_diag / theta_diag.norm(dim=0, keepdim=True)).to(target.device)

    def full_sw():
        with torch.no_grad():
            f = torch.cat([feats(model, x_diag[i:i + 256].to(device)) for i in range(0, n, 256)], 0)
            if not torch.isfinite(f).all():
                return float("nan")
            pa, _ = torch.sort(f @ theta_diag, dim=0)
            pb, _ = torch.sort(target @ theta_diag, dim=0)
            return float((pa - pb).pow(2).mean())

    sw_full_before = full_sw()
    opt = torch.optim.Adam(list(sp.values()), lr=float(p["lr"]))
    gen = torch.Generator().manual_seed(seed)
    snrs = torch.tensor([float(s) for s in p["snrs"]])
    log: List[Dict] = []
    skipped = 0
    for step in range(int(p["steps"])):
        i_src = torch.randperm(n, generator=gen)[:bs]
        i_tgt = torch.randperm(n, generator=gen)[:bs]
        snr = snrs[torch.randint(len(snrs), (bs,), generator=gen)]
        xn = add_noise(X[i_src], snr, family, p["mode"], ref_power, gen=gen, convention=p["convention"])
        f = feats(model, xn.to(device))
        sw = sliced_w2(f, target[i_tgt.to(target.device)], int(p["n_proj"]), gen)
        prox = sum((sp[k] - theta0[k]).pow(2).sum() for k in sp)
        loss = sw + float(p["lam"]) * prox
        if not torch.isfinite(loss):
            skipped += 1
            opt.zero_grad(set_to_none=True)
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(sp.values()), 5.0)
        opt.step()
        if step % log_every == 0 or step == int(p["steps"]) - 1:
            log.append({"step": step, "sw": sw.item(), "prox": float(prox.detach()), "loss": loss.item()})
    sw_full_after = full_sw()
    feats.close()
    for prm in model.parameters():
        prm.requires_grad_(False)
    drift = {k: float((sp[k].detach() - theta0[k]).norm()) for k in sp}
    return {"family": family, "seed": int(seed), "n_windows": int(n), "params": {k: (list(v) if isinstance(v, tuple) else v)
                                                                               for k, v in p.items()},
            "skipped_nonfinite_steps": skipped, "log": log,
            "sw_full_before": sw_full_before, "sw_full_after": sw_full_after, "param_drift_l2": drift,
            "score_parameter_names": sorted(sp)}
