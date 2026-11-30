#!/usr/bin/env python
"""Per-run Paper-2 manifest (one row per planned training run) for the preregistration freeze.

Columns: suite, experiment, dataset, variant, split_protocol, model_tag, seed, epochs, lr, cuda_safe,
eval/selection noise seeds, eval convention, noise families, SNR grid, resolved-config SHA-256 and the
code revision. The config hash excludes machine-specific keys (``paths.*``, ``data.root``,
``data.cache_dir``, ``results_dir``, ``device``) so it is identical on every machine.

Example (PowerShell, one line):
  python scripts/make_run_manifest.py --out docs/paper2/RUN_MANIFEST_RUNS.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phyq.suite import expand
from phyq.utils.config import interpolate

SUITES = ["lod_tierA", "lod_tierB_wdcnn", "lod_tierB_classbd", "lod_tierB_drsn", "lod_r3"]
MACHINE_KEYS = ("paths", "results_dir", "device")


def config_hash(cfg: dict) -> str:
    c = json.loads(json.dumps(cfg, default=str))
    for k in MACHINE_KEYS:
        c.pop(k, None)
    for k in ("root", "cache_dir"):
        c.get("data", {}).pop(k, None)
    blob = json.dumps(c, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def git_revision() -> str:
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                      stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                        text=True).strip()
        return rev + ("-dirty" if dirty else "")
    except Exception:
        return "unavailable"


def rows(suites=SUITES):
    rev = git_revision()
    for s in suites:
        for r in expand(str(ROOT / "configs" / "experiments" / f"{s}.yaml")):
            cfg = interpolate(r.cfg)
            e, sel = cfg.get("eval", {}), cfg.get("selection", {})
            yield {"suite": s, "experiment": r.exp, "dataset": r.dataset, "variant": r.variant,
                   "split_protocol": (cfg["data"].get("split") or {}).get("protocol", ""),
                   "model_tag": r.model_tag, "seed": r.seed,
                   "epochs": cfg["train"]["epochs"], "lr": cfg["train"]["lr"], "cuda_safe": cfg.get("cuda_safe", 0),
                   "train_aug_convention": cfg["train"].get("noise_aug", {}).get("snr_convention", "power"),
                   "selection_noise_seed": sel.get("noise_seed"),
                   "selection_convention": sel.get("snr_convention", "power"),
                   "eval_noise_seed": e.get("noise_seed"), "eval_convention": e.get("snr_convention", "power"),
                   "eval_noise_types": " ".join(map(str, e.get("noise_types", []))),
                   "eval_snr_modes": " ".join(map(str, e.get("snr_modes", []))),
                   "eval_snrs": " ".join(map(str, e.get("snrs", []))),
                   "config_sha256": config_hash(cfg), "code_revision": rev}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", nargs="+", default=SUITES)
    ap.add_argument("--out", default="docs/paper2/RUN_MANIFEST_RUNS.csv")
    ap.add_argument("--sha-out", default="docs/paper2/RUN_MANIFEST_SHA256.txt")
    a = ap.parse_args()
    rs = list(rows(a.suites))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rs)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    revs = sorted({r["code_revision"] for r in rs})
    if a.sha_out:
        Path(a.sha_out).write_text(f"{digest}  {out.as_posix()}\nruns: {len(rs)}\ncode_revision: {', '.join(revs)}\n",
                                   encoding="utf-8", newline="\n")
    if any(r.endswith("-dirty") for r in revs):
        print("WARNING: working tree is dirty; the freeze manifest must be generated from a clean commit")
    print(f"{len(rs)} planned runs -> {out}  sha256 {digest}")


if __name__ == "__main__":
    main()
