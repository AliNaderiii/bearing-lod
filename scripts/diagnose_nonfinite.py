#!/usr/bin/env python
"""Locate where a trained model first produces non-finite activations under a noisy test cell.

For every run folder (``config.yaml`` + ``model.pt``) below ``--root`` (or a single ``--run-dir``), the
first ``--max-batches`` test batches are corrupted exactly as in ``evaluate.predict`` (same
``eval_generator`` stream, batch size and convention) and passed through the model with forward hooks
on every module. Reported per cell: the first module (execution order) whose output is non-finite,
the max |activation| per module, the statistical-stream input (``stats_scaler`` input = the 11
statistical features) and the number of windows with non-finite logits.

Example (PowerShell, one line):
  python scripts/diagnose_nonfinite.py --root results/lod_smoke2 --cells sas1.0:-10:absolute sas1.5:-6:absolute student3:-6:absolute --out docs/paper2/data/diag_nonfinite_smoke2.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phyq.data.noise import add_noise, eval_generator
from phyq.models import build_model
from phyq.utils.config import load_yaml


def _maxabs(t):
    if not torch.is_tensor(t) or not t.is_floating_point() or t.numel() == 0:
        return None, True
    finite = bool(torch.isfinite(t).all())
    tf = t.detach().float()
    tf = torch.where(torch.isfinite(tf), tf, torch.zeros_like(tf))
    return float(tf.abs().max()), finite


def diagnose_model(model, batches, kind, snr, mode, convention, ref_power, noise_seed):
    """batches: list of (batch_index, x). Returns a dict with hook statistics."""
    model.eval()
    order, stats = [], {}

    def hook(name):
        def fn(mod, inp, out):
            o = out[0] if isinstance(out, (tuple, list)) else out
            mx, fin = _maxabs(o)
            if mx is None:
                return
            if name not in stats:
                order.append(name)
                stats[name] = {"max_abs": 0.0, "nonfinite": False}
            stats[name]["max_abs"] = max(stats[name]["max_abs"], mx)
            stats[name]["nonfinite"] |= not fin
            if name.endswith("stats_scaler") and inp:
                imx, ifin = _maxabs(inp[0])
                stats[name]["input_max_abs"] = max(stats[name].get("input_max_abs", 0.0), imx or 0.0)
                stats[name]["input_nonfinite"] = stats[name].get("input_nonfinite", False) or not ifin
        return fn

    handles = [m.register_forward_hook(hook(n)) for n, m in model.named_modules() if n]
    bad_windows = n_windows = 0
    input_max = 0.0
    try:
        with torch.no_grad():
            for b, x in batches:
                g = eval_generator(noise_seed, float(snr), kind, b)
                xn = add_noise(x.float(), float(snr), kind, mode, ref_power, gen=g, convention=convention)
                input_max = max(input_max, float(xn.abs().max()))
                dev = next(model.parameters()).device
                logits = model(xn.to(dev)).float()
                bad_windows += int((~torch.isfinite(logits).all(dim=1)).sum())
                n_windows += int(x.shape[0])
    finally:
        for h in handles:
            h.remove()
    first = next((n for n in order if stats[n]["nonfinite"]), None)
    top = sorted(order, key=lambda n: -stats[n]["max_abs"])[:15]
    stats_in = {n: {k: v for k, v in stats[n].items() if k.startswith("input")}
                for n in order if n.endswith("stats_scaler")}
    return {"first_nonfinite_module": first, "nonfinite_windows": bad_windows, "n_windows": n_windows,
            "noisy_input_max_abs": input_max, "stats_stream_input": stats_in,
            "top_max_abs_modules": [{"module": n, **stats[n]} for n in top],
            # execution trace up to (and 3 modules past) the first non-finite output
            "trace_to_first_nonfinite": ([{"module": n, **stats[n]} for n in order[:order.index(first) + 4]]
                                         if first else [])}


def diagnose_run(run_dir: Path, cells, max_batches: int, device):
    cfg = load_yaml(str(run_dir / "config.yaml"))
    from phyq.runner import get_data
    data = get_data(cfg)
    L = int(cfg["data"]["window"])
    model = build_model(cfg["model"], data.n_channels, len(data.class_names), L).to(device)
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device, weights_only=True), strict=True)
    ecfg = cfg.get("eval", {})
    bs = int(ecfg.get("batch_size", 256))
    seed = int(ecfg.get("noise_seed", 12345))
    conv = str(ecfg.get("snr_convention", "power"))
    dl = DataLoader(data.test, batch_size=bs, shuffle=False, num_workers=0)
    batches = []
    for b, (x, _) in enumerate(dl):
        if b >= max_batches:
            break
        batches.append((b, x))
    out = {"run_dir": str(run_dir), "model_tag": cfg.get("_model_tag"), "dataset": cfg["data"]["name"],
           "variant": cfg.get("_variant"), "snr_convention": conv, "eval_noise_seed": seed,
           "batch_size": bs, "max_batches": max_batches, "cells": {}}
    for kind, snr, mode in cells:
        out["cells"][f"{kind}|{mode}|{snr:g}"] = diagnose_model(model, batches, kind, snr, mode, conv,
                                                                data.ref_power, seed)
    return out


def parse_cell(s: str):
    kind, snr, mode = s.split(":")
    return kind, float(snr), mode


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--root", help="search run folders (config.yaml + model.pt) below this folder")
    g.add_argument("--run-dir")
    ap.add_argument("--cells", nargs="+", default=["sas1.0:-10:absolute", "sas1.5:-6:absolute",
                                                   "student3:-6:absolute"], help="kind:snr:mode")
    ap.add_argument("--max-batches", type=int, default=1)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from phyq.utils.misc import resolve_device
    device = resolve_device(a.device)
    cells = [parse_cell(c) for c in a.cells]
    runs = [Path(a.run_dir)] if a.run_dir else sorted(p.parent for p in Path(a.root).rglob("model.pt")
                                                       if (p.parent / "config.yaml").is_file())
    if not runs:
        raise SystemExit("no run folders with config.yaml + model.pt found")
    report = {"cells": a.cells, "runs": []}
    for r in runs:
        res = diagnose_run(r, cells, a.max_batches, device)
        report["runs"].append(res)
        for c, v in res["cells"].items():
            print(f"{res['model_tag']:>16s} {c:>24s}  nonfinite {v['nonfinite_windows']}/{v['n_windows']}  "
                  f"first: {v['first_nonfinite_module']}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=lambda o: o.item() if isinstance(o, np.generic) else str(o)),
                   encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
