#!/usr/bin/env python
"""R2 deployment calibration of a trained LSL model (preregistered H5), then evaluation.

For each run folder (config.yaml + model.pt of an LSL model) and each target family:
  1. take <= 2,000 healthy TRAIN-split windows (calibration seed 424242),
  2. calibrate only the LearnableScore parameters (phyq/engine/calibrate_lsl.py; backbone frozen),
  3. save model_r2_<family>.pt and evaluate it on that family over the evaluation grid of the run
     (G-SNR, {0,-6,-10} x {absolute, relative}) -> metrics_extra_r2_<family>.json.
Never trains the backbone, never touches test data during calibration, never overwrites.

Example (PowerShell, one line):
  python scripts/calibrate_lsl.py --root results/lod_tierA --models phyq_lsl_front --families sas1.0 sas1.5 classa0.1_0.01
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phyq.engine.calibrate_lsl import (CAL_SEED, R2_DEFAULTS, calibrate_r2, healthy_class_index,
                                       healthy_windows)
from phyq.models import build_model
from phyq.utils.config import load_yaml

sys.path.insert(0, str(ROOT / "scripts"))
from eval_only import evaluate_checkpoint, sha256_file  # noqa: E402

CONFIRMATORY = ["sas1.0", "sas1.5", "classa0.1_0.01"]   # the three Holm-family cells (PREREG H5)


def run_one(rd: Path, family: str, device, steps=None, batch_size=None):
    tag = f"r2_{family}"
    out_m, out_pt = rd / f"metrics_extra_{tag}.json", rd / f"model_{tag}.pt"
    if out_m.exists():
        print(f"  skip (exists) {out_m.name}")
        return True
    cfg = load_yaml(str(rd / "config.yaml"))
    if not (cfg["model"].get("score") or {}).get("enabled"):
        raise ValueError(f"{rd} is not an LSL model")
    from phyq.runner import get_data
    data = get_data(cfg)
    L = int(cfg["data"]["window"])
    model = build_model(cfg["model"], data.n_channels, len(data.class_names), L)
    model.load_state_dict(torch.load(rd / "model.pt", map_location="cpu", weights_only=True), strict=True)
    hl = healthy_class_index(data.class_names)
    xh = healthy_windows(data.train, hl, R2_DEFAULTS["n_max"], CAL_SEED)
    kw = {} if steps is None else {"steps": int(steps)}
    if batch_size is not None:
        kw["batch_size"] = int(batch_size)
    log = calibrate_r2(model, xh, data.ref_power, family, device, **kw)
    torch.save(model.state_dict(), out_pt)
    ecfg = cfg.setdefault("eval", {})
    ecfg["noise_types"] = [family]
    ecfg["snr_convention"] = "gsnr"
    ecfg["report_nonfinite"] = True
    seed = int(json.loads((rd / "metrics.json").read_text())["seed"]) if (rd / "metrics.json").is_file() else 0
    evaluate_checkpoint(cfg, data, out_pt, out_m, tag, seed, device,
                        provenance={"config_sha256": sha256_file(rd / "config.yaml"),
                                    "r1_checkpoint_sha256": sha256_file(rd / "model.pt"),
                                    "healthy_class": data.class_names[hl], "calibration": log,
                                    "variant": cfg.get("_variant"), "model_tag": cfg.get("_model_tag")})
    print(f"  saved {out_m.name}  drift {sum(log['param_drift_l2'].values()):.4f}  "
          f"full-sample SW {log['sw_full_before']:.4f} -> {log['sw_full_after']:.4f}")
    return True


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--root")
    g.add_argument("--run-dir")
    ap.add_argument("--models", nargs="+", default=["phyq_lsl_front"], help="model tags (with --root)")
    ap.add_argument("--families", nargs="+", default=CONFIRMATORY)
    ap.add_argument("--device", default=None)
    ap.add_argument("--steps", type=int, default=None, help="testing only; the preregistered value is the default")
    ap.add_argument("--batch-size", type=int, default=None, help="testing only (memory); default 64")
    a = ap.parse_args()
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if a.run_dir:
        runs = [Path(a.run_dir)]
    else:
        runs = sorted(p.parent for p in Path(a.root).rglob("model.pt")
                      if (p.parent / "config.yaml").is_file() and p.parent.parent.name in a.models)
    if not runs:
        sys.exit("No matching run folders")
    failed = []
    for i, rd in enumerate(runs, 1):
        for fam in a.families:
            print(f"[{i}/{len(runs)}] {rd} | {fam}")
            try:
                run_one(rd, fam, device, a.steps, a.batch_size)
            except Exception as e:  # keep going; report at the end
                print(f"  FAILED: {type(e).__name__}: {e}")
                failed.append(f"{rd}|{fam}")
    print(f"done; failed {len(failed)}")
    for f in failed:
        print("  ", f)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
