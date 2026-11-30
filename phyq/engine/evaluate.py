"""Deterministic (paired) evaluation under clean and noisy conditions."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.noise import add_noise, eval_generator
from .metrics import compute_metrics, no_decision_metrics


@torch.no_grad()
def predict(model, ds, device, batch_size: int = 256, snr: Optional[float] = None, kind: str = "white",
            mode: str = "relative", ref_power: Optional[torch.Tensor] = None, noise_seed: int = 12345,
            tta_shifts: int = 1, amp: bool = False, snr_convention: str = "power",
            return_gsnr: bool = False, return_info: bool = False, report_nonfinite: bool = False):
    """Return softmax probabilities. Noise is generated on CPU per batch from a fixed seed,
    so every model sees bit-identical noisy inputs (requires the same ``batch_size``). Optionally
    return the mean achieved G-SNR for this evaluation cell."""
    model.eval()
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    out = []
    achieved_gsnr = []
    nonfinite_windows = 0
    n_windows = 0
    bad_masks = []
    for b, (x, _) in enumerate(dl):
        n_windows += int(x.shape[0])
        if snr is not None:
            g = eval_generator(noise_seed, float(snr), kind, b)
            clean = x.float()
            x = add_noise(clean, float(snr), kind, mode, ref_power, gen=g, convention=snr_convention)
            if return_gsnr or (return_info and snr_convention == "gsnr"):
                noise = x.float() - clean
                s0 = torch.exp(torch.log(noise.abs() + 1e-30).mean(-1))
                cg = float(np.exp(0.5772156649015329))
                pref = clean.pow(2).mean(-1) if mode == "relative" else ref_power.to(clean.device).view(1, -1).expand_as(s0)
                achieved_gsnr.extend((10.0 * torch.log10(pref / (2.0 * cg * s0.square()).clamp_min(1e-30))).flatten().cpu().tolist())
        x = x.to(device, non_blocking=True)
        p = 0
        batch_bad = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
        L = x.shape[-1]
        for s in range(max(1, tta_shifts)):
            xs = torch.roll(x, shifts=int(s * L / tta_shifts), dims=-1) if s else x
            with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
                logits = model(xs)
            logits = logits.float()
            if report_nonfinite:
                batch_bad |= ~torch.isfinite(logits).all(dim=1)
                logits = torch.nan_to_num(logits, nan=0.0, posinf=3.0e38, neginf=-3.0e38)
            p = p + torch.softmax(logits, -1)
        nonfinite_windows += int(batch_bad.sum().item())
        bad_masks.append(batch_bad.cpu().numpy())
        out.append((p / max(1, tta_shifts)).cpu().numpy())
    probs = np.concatenate(out, 0) if out else np.zeros((0, 1))
    if return_info:
        return probs, {"achieved_gsnr_db": float(np.mean(achieved_gsnr)) if achieved_gsnr else None,
                       "nonfinite_windows": nonfinite_windows, "n_windows": n_windows,
                       "nonfinite_mask": (np.concatenate(bad_masks) if bad_masks else np.zeros(0, bool))}
    return (probs, float(np.mean(achieved_gsnr)) if achieved_gsnr else float("nan")) if return_gsnr else probs


def evaluate_grid(model, ds, device, n_classes: int, ecfg: Dict, ref_power: torch.Tensor,
                  amp: bool = False, tta_shifts: int = 1, keep_probs: bool = True) -> Dict:
    """Evaluate on clean data and on every (noise type, SNR mode, SNR) of the grid."""
    bs = int(ecfg.get("batch_size", 256))
    seed = int(ecfg.get("noise_seed", 12345))
    y = ds.labels
    res = {"clean": None, "noise": {}}
    probs_store = {}
    report_nonfinite = bool(ecfg.get("report_nonfinite", False))
    convention = str(ecfg.get("snr_convention", "power"))
    if convention not in ("power", "gsnr"):
        raise ValueError(f"eval.snr_convention must be power|gsnr, got {convention!r}")
    if convention == "gsnr":
        res["achieved_gsnr"] = {}
    if report_nonfinite:
        p, clean_info = predict(model, ds, device, bs, None, ref_power=ref_power, tta_shifts=tta_shifts,
                                amp=amp, return_info=True, report_nonfinite=True)
        res["nonfinite_output"] = {"clean": {"count": clean_info["nonfinite_windows"],
                                              "denominator": clean_info["n_windows"]}}
    else:
        p = predict(model, ds, device, bs, None, ref_power=ref_power, tta_shifts=tta_shifts, amp=amp)
    res["clean"] = compute_metrics(p, y, n_classes)
    probs_store["clean"] = p
    if report_nonfinite:                    # paper 2: no-decision metrics (non-finite window = error)
        res["clean"].update(no_decision_metrics(p, y, n_classes, clean_info["nonfinite_mask"]))
        probs_store["nf|clean"] = clean_info["nonfinite_mask"]
    for kind in ecfg.get("noise_types", ["white"]):
        for mode in ecfg.get("snr_modes", ["relative"]):
            for snr in ecfg.get("snrs", []):
                if report_nonfinite or convention == "gsnr":
                    p, info = predict(model, ds, device, bs, snr, kind, mode, ref_power, seed, tta_shifts, amp,
                                      snr_convention=convention, return_info=True,
                                      report_nonfinite=report_nonfinite)
                    if convention == "gsnr":
                        res["achieved_gsnr"].setdefault(kind, {}).setdefault(mode, {})[str(snr)] = info["achieved_gsnr_db"]
                    if report_nonfinite:
                        res["nonfinite_output"].setdefault(kind, {}).setdefault(mode, {})[str(snr)] = {
                            "count": info["nonfinite_windows"], "denominator": info["n_windows"]}
                else:
                    p = predict(model, ds, device, bs, snr, kind, mode, ref_power, seed, tta_shifts, amp)
                m = compute_metrics(p, y, n_classes)
                if report_nonfinite:
                    m.update(no_decision_metrics(p, y, n_classes, info["nonfinite_mask"]))
                    probs_store[f"nf|{kind}|{mode}|{snr}"] = info["nonfinite_mask"]
                res["noise"].setdefault(kind, {}).setdefault(mode, {})[str(snr)] = m
                probs_store[f"{kind}|{mode}|{snr}"] = p
    if report_nonfinite:
        def _records(obj):
            if isinstance(obj, dict) and "count" in obj and "denominator" in obj:
                return [obj]
            if isinstance(obj, dict):
                return [item for child in obj.values() for item in _records(child)]
            return []
        noise_records = _records({k: v for k, v in res["nonfinite_output"].items() if k != "clean"})
        res["nonfinite_output"]["noise_aggregate"] = {
            "count": int(sum(v["count"] for v in noise_records)),
            "denominator": int(sum(v["denominator"] for v in noise_records))}
    if keep_probs:
        res["_probs"] = probs_store
    return res


def selection_score(model, ds, device, n_classes: int, scfg: Dict, ref_power, amp=False) -> float:
    """Validation score used for early stopping / model selection: mean metric over the
    configured conditions (clean + SNRs x SNR definitions). Uses VAL only."""
    scores = []
    bs = int(scfg.get("batch_size", 256))
    modes = scfg.get("snr_modes") or [scfg.get("snr_mode", "relative")]
    conds = []
    for snr in scfg.get("snrs", [None]):
        if snr in (None, "clean"):
            conds.append((None, "relative"))
        else:
            conds += [(float(snr), m) for m in modes]
    for snr, mode in conds:
        p = predict(model, ds, device, bs, snr, scfg.get("noise_type", "white"), mode, ref_power,
                    int(scfg.get("noise_seed", 777)), amp=amp,
                    snr_convention=str(scfg.get("snr_convention", "power")))
        scores.append(compute_metrics(p, ds.labels, n_classes)[scfg.get("metric", "macro_f1")])
    return float(np.mean(scores))
