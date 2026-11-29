#!/usr/bin/env python
"""Paper-1 continuity cell (exploratory, outside the Holm family).

For every finished run below ``--root`` (folder with config.yaml + model.pt), evaluate the saved
checkpoint on the paper-1 ``impulsive`` family with the paper-1 **power** SNR convention at
{0, -6, -10} dB absolute. Writes ``metrics_extra_<tag>.json`` next to each run (never overwrites,
never trains) and a summary table.

Example (PowerShell, one line):
  python scripts/eval_continuity.py --root results/lod_tierA --out docs/paper2/data/continuity_impulsive_power.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = "continuity_impulsive_power"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default=TAG)
    a = ap.parse_args()
    runs = sorted(p.parent for p in Path(a.root).rglob("model.pt") if (p.parent / "config.yaml").is_file())
    if not runs:
        sys.exit(f"No run folders with config.yaml + model.pt under {a.root}")
    summary, failed = [], []
    for i, rd in enumerate(runs, 1):
        out = rd / f"metrics_extra_{a.tag}.json"
        print(f"[{i}/{len(runs)}] {rd}")
        if not out.exists():
            cmd = [sys.executable, str(ROOT / "scripts" / "eval_only.py"), "--run-dir", str(rd), "--tag", a.tag,
                   "eval.snr_convention=power", "eval.report_nonfinite=true", "eval.noise_types=[impulsive]",
                   "eval.snr_modes=[absolute]", "eval.snrs=[0,-6,-10]"]
            if subprocess.run(cmd, cwd=ROOT).returncode != 0 or not out.exists():
                failed.append(str(rd))
                continue
        r = json.loads(out.read_text(encoding="utf-8"))
        row = {"run_dir": str(rd.relative_to(Path(a.root))), "model_tag": r["_eval_only"].get("model_tag"),
               "checkpoint_sha256": r["_eval_only"]["checkpoint_sha256"], "cells": {}}
        for snr, m in r["noise"]["impulsive"]["absolute"].items():
            nf = r.get("nonfinite_output", {}).get("impulsive", {}).get("absolute", {}).get(snr, {})
            row["cells"][snr] = {"acc": m.get("acc"), "macro_f1": m.get("macro_f1", m.get("f1")),
                                 "nonfinite": nf.get("count"), "n": nf.get("denominator")}
        summary.append(row)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"tag": a.tag, "noise": "impulsive", "snr_convention": "power",
                                       "snr_mode": "absolute", "snrs": [0, -6, -10], "exploratory": True,
                                       "runs": summary, "failed": failed}, indent=2), encoding="utf-8")
    print(f"{len(summary)} runs summarised -> {a.out}; failed {len(failed)}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
