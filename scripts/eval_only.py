#!/usr/bin/env python
"""Evaluate a saved checkpoint on additional noise cells without retraining.

Example:
  python scripts/eval_only.py --dataset cwru --model phyq_paper --variant within_3HP \
      --checkpoint results/lod/cwru/within_3HP/phyq_lsl_front/seed0/model.pt \
      --tag sas_gsnr --noise-types sas1.0 sas1.5 classa0.1_0.01 --snr-modes absolute \
      --snrs 0 -6 -10 eval.snr_convention=gsnr

Config overrides are accepted as trailing key=value arguments. Existing metrics_extra files
are never overwritten.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import torch

# Make both `python scripts/eval_only.py` and `import scripts.eval_only` work.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phyq.engine.evaluate import evaluate_grid
from phyq.models import build_model
from phyq.runner import get_data
from phyq.suite import build_run_config
from phyq.utils.misc import resolve_device, save_json


def evaluate_checkpoint(cfg, data, checkpoint, output, tag, seed=0, device=None):
    """Load a checkpoint and evaluate it on ``data.test``; never trains or overwrites output."""
    checkpoint, output = Path(checkpoint), Path(output)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing evaluation: {output}")
    device = device or resolve_device(cfg.get("device", "auto"))
    L = int(cfg["data"]["window"])
    model = build_model(cfg["model"], data.n_channels, len(data.class_names), L).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    ecfg = dict(cfg.get("eval", {}))
    if "recorded" in (ecfg.get("noise_types") or []):
        from phyq.data.noise import set_recorded_bank
        from phyq.data.noise_bank import build_bank
        set_recorded_bank(build_bank(cfg, data.fs))
    res = evaluate_grid(model, data.test, device, len(data.class_names), ecfg,
                        data.ref_power, amp=False, keep_probs=False)
    res["_eval_only"] = {"checkpoint": str(checkpoint), "tag": tag, "seed": int(seed),
                         "model": cfg["model"]["name"], "dataset": cfg["data"]["name"],
                         "noise_types": ecfg.get("noise_types"), "snr_modes": ecfg.get("snr_modes"),
                         "snrs": ecfg.get("snrs"), "snr_convention": ecfg.get("snr_convention", "power")}
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(res, str(output))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model", default="phyq_paper")
    ap.add_argument("--variant", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--noise-types", nargs="+")
    ap.add_argument("--snr-modes", nargs="+", choices=["relative", "absolute"])
    ap.add_argument("--snrs", nargs="+", type=float)
    ap.add_argument("overrides", nargs="*", help="config key=value overrides")
    a = ap.parse_args()
    checkpoint = Path(a.checkpoint).resolve()
    out = checkpoint.parent / f"metrics_extra_{a.tag}.json"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing evaluation: {out}")
    cfg = build_run_config(a.dataset, a.model, a.variant, a.overrides)
    if a.noise_types: cfg["eval"]["noise_types"] = a.noise_types
    if a.snr_modes: cfg["eval"]["snr_modes"] = a.snr_modes
    if a.snrs: cfg["eval"]["snrs"] = a.snrs
    data = get_data(cfg)
    evaluate_checkpoint(cfg, data, checkpoint, out, a.tag, a.seed)
    print(f"Saved additional evaluation to {out}")


if __name__ == "__main__":
    main()
