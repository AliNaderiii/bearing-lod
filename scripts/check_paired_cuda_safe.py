#!/usr/bin/env python
"""Fail if paired Paper-2 model arms used different cuda_safe levels."""
import argparse
import json
from pathlib import Path

PAIRS = [("phyq_nomed", "phyq_lsl_front"), ("phyq_nomed", "phyq_lsl_all"),
         ("phyq_linear", "noquad_lsl"), ("wdcnn", "wdcnn_lsl"),
         ("classbd", "classbd_lsl"), ("phyq_nomed", "phyq_linear"),
         ("phyq_lsl_front", "phyq_rc_imp"), ("phyq_nomed", "phyq_rc_imp")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/lod")
    p.add_argument("--pairs", nargs="*", default=None,
                   help="optional model pairs as left:right; defaults to preregistered pairs")
    a = p.parse_args()
    pairs = [tuple(q.split(":", 1)) for q in a.pairs] if a.pairs else PAIRS
    # Pair within the same dataset, variant, and seed directory.
    bad = []
    checked = 0
    for f in Path(a.root).rglob("metrics.json"):
        model_dir, seed_dir = f.parent.parent.name, f.parent.name
        for left, right in pairs:
            if model_dir != left:
                continue
            other = f.parents[2] / right / seed_dir / "metrics.json"
            if not other.exists():
                continue
            x, y = json.loads(f.read_text()), json.loads(other.read_text())
            checked += 1
            if x.get("cuda_safe") != y.get("cuda_safe"):
                bad.append((str(f), str(other), x.get("cuda_safe"), y.get("cuda_safe")))
    if bad:
        for row in bad: print("MISMATCH", *row)
        raise SystemExit(f"FAIL: {len(bad)} paired cuda_safe mismatch(es) among {checked} pairs")
    if not checked:
        raise SystemExit("No complete paired runs found; check results root and model tags")
    print(f"OK: {checked} complete pairs have matched cuda_safe levels")

if __name__ == "__main__": main()
