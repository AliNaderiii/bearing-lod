#!/usr/bin/env python
"""Evaluate a saved checkpoint on additional noise cells without retraining.

The model and data are rebuilt from the run's OWN ``config.yaml`` (dumped by the runner next to
``model.pt``); only ``eval.*`` settings may be changed. Existing outputs are never overwritten.

Example (PowerShell, one line):
  python scripts/eval_only.py --run-dir results/lod/cwru/within_3HP/phyq_lsl_front/seed0 --tag imp_power --noise-types impulsive --snr-modes absolute --snrs 0 -6 -10 eval.snr_convention=power
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phyq.engine.evaluate import evaluate_grid
from phyq.models import build_model
from phyq.utils.config import _parse_scalar, load_yaml, set_dotted
from phyq.utils.misc import resolve_device, save_json


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_checkpoint(cfg, data, checkpoint, output, tag, seed=0, device=None, provenance=None):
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
    res["_eval_only"] = {"checkpoint": str(checkpoint), "checkpoint_sha256": sha256_file(checkpoint),
                         "tag": tag, "seed": int(seed),
                         "model": cfg["model"]["name"], "dataset": cfg["data"]["name"],
                         "noise_types": ecfg.get("noise_types"), "snr_modes": ecfg.get("snr_modes"),
                         "snrs": ecfg.get("snrs"), "snr_convention": ecfg.get("snr_convention", "power"),
                         "noise_seed": ecfg.get("noise_seed"), **(provenance or {})}
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(res, str(output))
    return res


def load_run_config(run_dir: Path, eval_overrides=None):
    """Run config from ``config.yaml``; only ``eval.*`` overrides are accepted."""
    cfg_path = run_dir / "config.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"{cfg_path} (eval_only needs the run's own config.yaml)")
    cfg = load_yaml(str(cfg_path))
    for ov in eval_overrides or []:
        if "=" not in ov:
            raise ValueError(f"Override must be key=value, got {ov!r}")
        k, v = ov.split("=", 1)
        if not k.strip().startswith("eval."):
            raise ValueError(f"eval_only accepts eval.* overrides only, got {k!r}")
        set_dotted(cfg, k.strip(), _parse_scalar(v.strip()))
    return cfg, cfg_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="run folder with config.yaml, model.pt, metrics.json")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--noise-types", nargs="+")
    ap.add_argument("--snr-modes", nargs="+", choices=["relative", "absolute"])
    ap.add_argument("--snrs", nargs="+", type=float)
    ap.add_argument("overrides", nargs="*", help="eval.* key=value overrides only")
    a = ap.parse_args()
    run_dir = Path(a.run_dir).resolve()
    checkpoint = run_dir / "model.pt"
    out = run_dir / f"metrics_extra_{a.tag}.json"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing evaluation: {out}")
    cfg, cfg_path = load_run_config(run_dir, a.overrides)
    if a.noise_types: cfg["eval"]["noise_types"] = a.noise_types
    if a.snr_modes: cfg["eval"]["snr_modes"] = a.snr_modes
    if a.snrs: cfg["eval"]["snrs"] = a.snrs
    seed = 0
    mpath = run_dir / "metrics.json"
    if mpath.is_file():
        m = json.loads(mpath.read_text(encoding="utf-8"))
        seed = int(m.get("seed", 0))
        for key, want in (("dataset", cfg["data"]["name"]), ("variant", cfg.get("_variant"))):
            if m.get(key) is not None and want is not None and m.get(key) != want:
                raise ValueError(f"metrics.json {key}={m.get(key)!r} does not match config.yaml {want!r}")
    if run_dir.name.startswith("seed") and run_dir.name[4:].isdigit() and int(run_dir.name[4:]) != seed:
        raise ValueError(f"run folder {run_dir.name} does not match metrics.json seed {seed}")
    from phyq.runner import get_data
    data = get_data(cfg)
    evaluate_checkpoint(cfg, data, checkpoint, out, a.tag, seed,
                        provenance={"config_sha256": sha256_file(cfg_path),
                                    "variant": cfg.get("_variant"), "model_tag": cfg.get("_model_tag")})
    print(f"Saved additional evaluation to {out}")


if __name__ == "__main__":
    main()
