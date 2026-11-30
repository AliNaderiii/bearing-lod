#!/usr/bin/env python
"""Config parity between the Paper-2 suites and the paper-1 runs (feedback 03, B2).

1. Every Paper-2 NON-LSL arm is compared, key by key, with the resolved ``config.yaml`` that paper 1
   dumped for the same dataset/variant (seed 0) under ``--paper1-root`` (default
   ``D:/PhyQ-Bearing/results``). Shared keys with different values FAIL, except the allowed set:
   ``eval.*``, ``model.score.*``, ``save_checkpoint``, ``cuda_safe``, internal ``_*`` keys, ``paths.*``,
   ``data.root``, ``data.cache_dir``, ``results_dir``, ``device``, and ``train.amp`` for non-PhyQ baselines (Paper 2 evaluates every arm in
   float32 so that float16 overflow cannot create artificial non-finite outputs under heavy-tailed
   noise). Keys present on one side only are listed for REVIEW (they fail only if
   ``--strict-new-keys``), except new keys with their paper-1-equivalent default
   (``train.noise_aug.snr_convention: power``, ``selection.snr_convention: power``).
2. Every LSL arm must differ from its non-LSL partner ONLY in ``model.score.*``.

Example (PowerShell, one line):
  python scripts/check_config_parity.py --paper1-root D:/PhyQ-Bearing/results --out docs/paper2/data/config_parity.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phyq.suite import expand
from phyq.utils.config import interpolate, load_yaml

SUITES = ["lod_tierA", "lod_tierB_wdcnn", "lod_tierB_classbd", "lod_tierB_drsn", "lod_r3"]
TUNED = {"cwru", "ims", "nrel", "sdust"}           # paper-1 main_tuned tasks; PU = main_benchmark
PAPER1 = {                                          # paper-2 tag -> paper-1 tag (experiment by task)
    "phyq_nomed": "phyq_nomed", "phyq_linear": "phyq_nomed_noquad", "phyq_rc_imp": "phyq_rc_imp",
    "wdcnn": "wdcnn", "classbd": "classbd", "drsn_cw": "drsn",
}
PARTNER = {"phyq_lsl_front": "phyq_nomed", "phyq_lsl_all": "phyq_nomed", "noquad_lsl": "phyq_linear",
           "wdcnn_lsl": "wdcnn", "classbd_lsl": "classbd",
           **{f"phyq_lsl_front_r3_{f}": "phyq_lsl_front" for f in ("sas1.0", "sas1.5", "classa0.1_0.01")}}
# R3 arms may differ from phyq_lsl_front only in the training-noise family and its (G-SNR) convention.
PARTNER_ALLOWED = {f"phyq_lsl_front_r3_{f}": ("train.noise_aug.types", "train.noise_aug.snr_convention")
                   for f in ("sas1.0", "sas1.5", "classa0.1_0.01")}
IGNORE_PREFIX = ("eval.", "model.score.", "paths.", "_")
IGNORE_KEYS = {"save_checkpoint", "cuda_safe", "results_dir", "device",
               "data.root", "data.cache_dir"}          # machine-specific folders, not protocol
NEW_KEY_DEFAULTS = {"train.noise_aug.snr_convention": "power", "selection.snr_convention": "power",
                    "model.fusion": "gated"}   # paper-1 code had no key; its only behaviour was gated fusion
# Paper-1 CWRU config.yaml files say channels [DE, FE], but every reported CWRU run used DE only (C=1 in each
# train.log: the signal cache had been built with [DE]; documented in configs/datasets/cwru.yaml, v10.5).
# The difference is accepted only when the reference run's own log confirms the effective channel count.
LOG_C = re.compile(r"\|\s*C=(\d+)\s*\|")


def effective_channels(ref_cfg_path: Path):
    for log in sorted(ref_cfg_path.parent.glob("*.log")):
        m = LOG_C.search(log.read_text(encoding="utf-8", errors="replace"))
        if m:
            return int(m.group(1)), log.name
    return None, None


def paper1_experiment(tag: str, dataset: str) -> str:
    if tag == "phyq_rc_imp":
        return "robust"
    return "main_tuned" if dataset in TUNED else "main_benchmark"


def flatten(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


def ignored(key: str) -> bool:
    return key in IGNORE_KEYS or key.startswith(IGNORE_PREFIX) or any(
        part.startswith("_") for part in key.split("."))


def same(a, b) -> bool:
    if a == b:
        return True
    try:                                   # '1e-3' (string from an old YAML) vs 0.001
        return float(a) == float(b)
    except (TypeError, ValueError):
        return False


def compare(new: dict, old: dict, allow=()):
    fn, fo = flatten(new), flatten(old)
    changed, only_new, only_old = [], [], []
    for k in sorted(set(fn) | set(fo)):
        if ignored(k) or k in allow:
            continue
        if k in fn and k in fo:
            if not same(fn[k], fo[k]):
                changed.append({"key": k, "paper2": fn[k], "reference": fo[k]})
        elif k in fn:
            if k in NEW_KEY_DEFAULTS and same(fn[k], NEW_KEY_DEFAULTS[k]):
                continue
            only_new.append({"key": k, "paper2": fn[k]})
        else:
            only_old.append({"key": k, "reference": fo[k]})
    return changed, only_new, only_old


def resolved_specs(suites):
    specs = {}
    for s in suites:
        for r in expand(str(ROOT / "configs" / "experiments" / f"{s}.yaml")):
            key = (r.dataset, r.variant, r.model_tag)
            if key not in specs:                       # seed does not enter the config
                specs[key] = interpolate(r.cfg)
    return specs


def run(paper1_root: Path, suites=SUITES, strict_new_keys=False):
    specs = resolved_specs(suites)
    report = {"paper1_root": str(paper1_root), "suites": list(suites), "checks": []}
    fail = 0
    for (ds, var, tag), cfg in sorted(specs.items()):
        row = {"dataset": ds, "variant": var, "model_tag": tag}
        if tag in PARTNER:
            partner = specs.get((ds, var, PARTNER[tag]))
            row["reference"] = f"paper-2 partner {PARTNER[tag]}"
            if partner is None:
                row["status"] = "MISSING_PARTNER"
            else:
                fn, fp = flatten(cfg), flatten(partner)
                extra = PARTNER_ALLOWED.get(tag, ())
                diff = sorted(k for k in set(fn) | set(fp)
                              if not k.startswith(("model.score.", "_")) and k not in extra
                              and not same(fn.get(k), fp.get(k)))
                row["changed"] = [{"key": k, "paper2": fn.get(k), "reference": fp.get(k)} for k in diff]
                row["status"] = "FAIL" if diff else "OK"
        elif tag in PAPER1:
            exp = paper1_experiment(tag, ds)
            path = paper1_root / exp / ds / var / PAPER1[tag] / "seed0" / "config.yaml"
            row["reference"] = str(path)
            if not path.is_file():
                row["status"] = "MISSING_PAPER1_CONFIG"
            else:
                allow = ("train.amp",) if not tag.startswith("phyq") else ()
                changed, only_new, only_old = compare(cfg, load_yaml(str(path)), allow)
                keep = []
                for c in changed:
                    if c["key"] == "data.channels" and isinstance(c["paper2"], list):
                        n_eff, log = effective_channels(path)
                        if n_eff is not None and n_eff == len(c["paper2"]):
                            row.setdefault("documented", []).append(
                                {**c, "note": f"paper-1 run used C={n_eff} per {log}"})
                            continue
                    keep.append(c)
                changed = keep
                row.update(changed=changed, only_paper2=only_new, only_paper1=only_old)
                bad = bool(changed) or (strict_new_keys and (only_new or only_old))
                row["status"] = "FAIL" if bad else ("REVIEW" if (only_new or only_old) else "OK")
        else:
            row["status"] = "UNMAPPED_TAG"
        fail += row["status"] not in ("OK", "REVIEW")
        report["checks"].append(row)
    report["n_checked"] = len(report["checks"])
    report["n_fail"] = fail
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper1-root", default="D:/PhyQ-Bearing/results")
    ap.add_argument("--suites", nargs="+", default=SUITES)
    ap.add_argument("--strict-new-keys", action="store_true")
    ap.add_argument("--out", default="docs/paper2/data/config_parity.json")
    a = ap.parse_args()
    root = Path(a.paper1_root)
    if not root.is_dir():
        raise SystemExit(f"paper-1 results folder not found: {root}")
    rep = run(root, a.suites, a.strict_new_keys)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    for r in rep["checks"]:
        if r["status"] != "OK":
            extra = "; ".join(f"{c['key']}: {c.get('paper2')!r} vs {c.get('reference')!r}" for c in r.get("changed", []))
            review = ", ".join(c["key"] for c in r.get("only_paper2", []) + r.get("only_paper1", []))
            print(f"{r['status']:>22s} {r['dataset']}/{r['variant']}/{r['model_tag']}  {extra}"
                  + (f"  [one-sided keys: {review}]" if review else ""))
    n_doc = sum(1 for r in rep["checks"] if r.get("documented"))
    print(f"{rep['n_checked']} configs checked, {rep['n_fail']} failing, {n_doc} with a documented "
          f"log-verified difference (CWRU channels) -> {out}")
    if rep["n_fail"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
