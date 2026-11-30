#!/usr/bin/env python
"""Paper-2 preregistered analysis (PREREG sections 1 and 5). Frozen with the preregistration.

Reads results/<suite name = lod>/<dataset>/<variant>/<tag>/seed<k>/{metrics.json, test_probs.npz,
metrics_extra_r2_<family>.json} and writes one JSON (all numbers) plus a Markdown summary.

Primary metric everywhere: macro-F1 with the *no-decision* convention (``macro_f1_nd``: a window with
non-finite logits is an error for its true class and is credited to no class). The legacy paper-1 view
(``macro_f1``: nan_to_num, argmax -> class 0) and accuracy are reported as sensitivity analyses.

Confirmatory analyses
  H3  Gaussian non-inferiority, PhyQ+LSL-front vs phyq_nomed, white noise, absolute, {clean,0,-6,-10} dB,
      34 task/seed pairs. Statistic: unweighted mean over pairs of the per-pair macro-F1 difference.
      Uncertainty: hierarchical paired window bootstrap (B=2000, seed 2027): in each replicate the test
      windows of every pair are resampled with replacement (same indices for both arms) and the mean
      difference recomputed. One-sided 95% lower bound = 5th percentile. Supported iff the lower bound
      exceeds -1.0 point in ALL four conditions (intersection-union test, no multiplicity adjustment).
      Secondary: noquad_lsl vs phyq_linear, same rule.
  Holm family (6 contrasts): {phyq_lsl_front vs phyq_nomed, noquad_lsl vs phyq_linear} x {sas1.0, sas1.5,
      classa0.1_0.01} at absolute -6 dB G-SNR. One-sided Wilcoxon signed-rank (alternative 'greater',
      zero_method 'wilcox', scipy default exact/normal choice) over the task/seed pair differences of
      macro_f1_nd; Holm step-down at familywise alpha 0.05. Effect: mean and median difference with a
      two-sided 95% hierarchical window-bootstrap CI.
  H4  Every Tier-A LSL run (phyq_lsl_front, phyq_lsl_all, noquad_lsl) has zero non-finite outputs over all
      evaluated windows x conditions (clean + 60 noisy cells). Missing/failed runs are listed and prevent
      a 'supported' verdict. Tier-B and R3 LSL runs are reported separately.
  H5  For each family F in {sas1.0, sas1.5, classa0.1_0.01} over the 18 H5 task/seed units (CWRU 4x3,
      SDUST 3, art2real 3), absolute -6 dB: gain_R2 = mean(R2 - nomed), gain_R3 = mean(R3 - nomed), where
      R2 = phyq_lsl_front after scripts/calibrate_lsl.py and R3 = phyq_lsl_front_r3_<F>. If gain_R3 <= 0
      H5 is 'not estimable' for F. Otherwise supported for F iff gain_R2 / gain_R3 >= 0.8 (point estimate);
      a 95% percentile CI from resampling the units (B=2000, seed 2027) is reported.

Example (PowerShell, one line):
  python scripts/lod_analysis.py --root results/lod --out docs/paper2/results/analysis.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

B_BOOT = 2000
BOOT_SEED = 2027
NI_MARGIN = -1.0
ALPHA = 0.05
H5_THRESHOLD = 0.8
METRIC = "macro_f1_nd"
FAMILIES = ["white", "pink", "impulsive", "sas1.0", "sas1.5", "sas1.8", "classa0.1_0.01",
            "student1.5", "student3", "student5"]
MODES = ["absolute", "relative"]
SNRS = ["0", "-6", "-10"]
H3_CONDITIONS = [("clean", None, None), ("white", "absolute", "0"), ("white", "absolute", "-6"),
                 ("white", "absolute", "-10")]
HOLM_CELLS = [("sas1.0", "absolute", "-6"), ("sas1.5", "absolute", "-6"), ("classa0.1_0.01", "absolute", "-6")]
PRIMARY = ("phyq_lsl_front", "phyq_nomed")
SECONDARY = ("noquad_lsl", "phyq_linear")
EXPLORATORY_PAIRS = [("phyq_lsl_all", "phyq_nomed"), ("phyq_lsl_front", "phyq_rc_imp"),
                     ("phyq_lsl_front", "phyq_lsl_all"), ("phyq_lsl_front", "noquad_lsl"),
                     ("wdcnn_lsl", "wdcnn"), ("classbd_lsl", "classbd")]
TIER_A_LSL = ["phyq_lsl_front", "phyq_lsl_all", "noquad_lsl"]
OTHER_LSL = ["wdcnn_lsl", "classbd_lsl"] + [f"phyq_lsl_front_r3_{f}" for f in ("sas1.0", "sas1.5", "classa0.1_0.01")]
H5_FAMILIES = ["sas1.0", "sas1.5", "classa0.1_0.01"]


# ------------------------------------------------------------------------------------------ task lists
def tier_a_units() -> List[Tuple[str, str, int]]:
    from phyq.suite import expand
    seen = []
    for r in expand(str(ROOT / "configs" / "experiments" / "lod_tierA.yaml")):
        u = (r.dataset, r.variant, int(r.seed))
        if u not in seen:
            seen.append(u)
    return seen


def h5_units(units):
    return [u for u in units if u[0] == "cwru" or u[0] == "sdust" or (u[0] == "pu" and u[1] == "art2real")]


# ------------------------------------------------------------------------------------------ loading
def run_dir(root: Path, unit, tag) -> Path:
    ds, var, seed = unit
    return root / ds / var / tag / f"seed{seed}"


def load_json(p: Path) -> Optional[dict]:
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def cell(test: dict, fam, mode, snr, key=METRIC):
    m = test["clean"] if fam == "clean" else test["noise"][fam][mode][snr]
    if key not in m:
        raise KeyError(f"{key} missing (run was not evaluated with eval.report_nonfinite=true)")
    return float(m[key])


def npz_key(fam, mode, snr):
    return "clean" if fam == "clean" else f"{fam}__{mode}__{snr}"


def load_pred(rd: Path, fam, mode, snr):
    z = np.load(rd / "test_probs.npz")
    k = npz_key(fam, mode, snr)
    pred = z[k].argmax(1).astype(np.int64)
    nf = f"nf__{k}"
    if nf in z.files:
        pred[z[nf].astype(bool)] = -1
    return z["y"].astype(np.int64), pred, int(z[k].shape[1])


# ------------------------------------------------------------------------------------------ statistics
def macro_f1(y, pred, k) -> float:
    """sklearn f1_score(average='macro', labels=range(k), zero_division=0) with pred=-1 = no decision."""
    ok = pred == y
    tp = np.bincount(y[ok], minlength=k)[:k].astype(float)
    pc = np.bincount(pred[pred >= 0], minlength=k)[:k].astype(float)
    tc = np.bincount(y, minlength=k)[:k].astype(float)
    den = pc + tc
    f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)
    return float(f1.mean() * 100)


def hierarchical_bootstrap(pairs, b=B_BOOT, seed=BOOT_SEED) -> np.ndarray:
    """pairs: list of (y, pred_a, pred_b, n_classes). Returns B replicates of the mean per-pair F1 difference."""
    rng = np.random.default_rng(seed)
    out = np.zeros(b)
    for y, pa, pb, k in pairs:
        n = len(y)
        idx = rng.integers(0, n, size=(b, n))
        for i in range(b):
            j = idx[i]
            out[i] += macro_f1(y[j], pa[j], k) - macro_f1(y[j], pb[j], k)
    return out / max(1, len(pairs))


def holm(pvals: Dict[str, float], alpha=ALPHA) -> Dict[str, dict]:
    order = sorted(pvals, key=lambda k: pvals[k])
    m, out, stop = len(order), {}, False
    running = 0.0
    for i, k in enumerate(order):
        adj = min(1.0, max(running, (m - i) * pvals[k]))
        running = adj
        rej = (not stop) and pvals[k] <= alpha / (m - i)
        if not rej:
            stop = True
        out[k] = {"p": pvals[k], "p_holm": adj, "reject": bool(rej)}
    return out


def wilcoxon_greater(d: np.ndarray) -> float:
    from scipy.stats import wilcoxon
    d = np.asarray(d, float)
    if len(d) == 0 or np.all(d == 0):
        return 1.0
    return float(wilcoxon(d, alternative="greater", zero_method="wilcox").pvalue)


# ------------------------------------------------------------------------------------------ analyses
def paired_points(root, units, a, b, fam, mode, snr, key=METRIC):
    rows, missing = [], []
    for u in units:
        ma, mb = load_json(run_dir(root, u, a) / "metrics.json"), load_json(run_dir(root, u, b) / "metrics.json")
        if ma is None or mb is None:
            missing.append("/".join(map(str, u)))
            continue
        rows.append((u, cell(ma["test"], fam, mode, snr, key), cell(mb["test"], fam, mode, snr, key)))
    return rows, missing


def window_pairs(root, units, a, b, fam, mode, snr):
    out = []
    for u in units:
        ra, rb = run_dir(root, u, a), run_dir(root, u, b)
        if not ((ra / "test_probs.npz").is_file() and (rb / "test_probs.npz").is_file()):
            continue
        ya, pa, ka = load_pred(ra, fam, mode, snr)
        yb, pb, kb = load_pred(rb, fam, mode, snr)
        if not np.array_equal(ya, yb) or ka != kb:
            raise ValueError(f"test labels/classes differ between {ra} and {rb}")
        out.append((ya, pa, pb, ka))
    return out


def h3(root, units, a, b, b_boot):
    res, ok_all = {}, True
    for fam, mode, snr in H3_CONDITIONS:
        name = "clean" if fam == "clean" else f"{fam}|{mode}|{snr}"
        rows, missing = paired_points(root, units, a, b, fam, mode, snr)
        d = np.array([x[1] - x[2] for x in rows])
        wp = window_pairs(root, units, a, b, fam, mode, snr)
        boot = hierarchical_bootstrap(wp, b_boot) if wp else np.array([np.nan])
        lb = float(np.percentile(boot, 5)) if wp else float("nan")
        passed = bool(len(rows) == len(units) and len(wp) == len(units) and lb > NI_MARGIN)
        ok_all &= passed
        acc_rows, _ = paired_points(root, units, a, b, fam, mode, snr, "acc_nd")
        res[name] = {"n_pairs": len(rows), "missing": missing, "mean_diff": float(d.mean()) if len(d) else None,
                     "one_sided_95_lower": lb, "margin": NI_MARGIN, "noninferior": passed,
                     "mean_diff_acc_nd": float(np.mean([x[1] - x[2] for x in acc_rows])) if acc_rows else None,
                     "per_pair": [{"unit": "/".join(map(str, u)), "a": va, "b": vb} for u, va, vb in rows]}
    return {"contrast": f"{a} - {b}", "supported": bool(ok_all), "conditions": res}


def holm_family(root, units, b_boot):
    pv, details = {}, {}
    for a, b in (PRIMARY, SECONDARY):
        for fam, mode, snr in HOLM_CELLS:
            key = f"{a} vs {b} | {fam}|{mode}|{snr}"
            rows, missing = paired_points(root, units, a, b, fam, mode, snr)
            d = np.array([x[1] - x[2] for x in rows])
            pv[key] = wilcoxon_greater(d)
            wp = window_pairs(root, units, a, b, fam, mode, snr)
            boot = hierarchical_bootstrap(wp, b_boot) if wp else None
            legacy, _ = paired_points(root, units, a, b, fam, mode, snr, "macro_f1")
            details[key] = {"n_pairs": len(rows), "missing": missing,
                            "mean_diff": float(d.mean()) if len(d) else None,
                            "median_diff": float(np.median(d)) if len(d) else None,
                            "ci95_two_sided": ([float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
                                               if boot is not None else None),
                            "n_positive": int((d > 0).sum()), "n_zero": int((d == 0).sum()),
                            "mean_diff_legacy_macro_f1": float(np.mean([x[1] - x[2] for x in legacy])) if legacy else None}
    adj = holm(pv)
    for k in details:
        details[k].update(adj[k])
    return details


def nonfinite_total(m: dict) -> Tuple[int, int]:
    nf = m["test"].get("nonfinite_output")
    if nf is None:
        raise KeyError("nonfinite_output missing")
    c = nf["clean"]["count"] + nf["noise_aggregate"]["count"]
    n = nf["clean"]["denominator"] + nf["noise_aggregate"]["denominator"]
    return int(c), int(n)


def h4(root, units, tags, planned_only=True):
    rows, missing, total_c, total_n = [], [], 0, 0
    for tag in tags:
        for u in units:
            m = load_json(run_dir(root, u, tag) / "metrics.json")
            if m is None:
                missing.append(f"{tag}:{'/'.join(map(str, u))}")
                continue
            c, n = nonfinite_total(m)
            total_c += c
            total_n += n
            rows.append({"tag": tag, "unit": "/".join(map(str, u)), "nonfinite": c, "denominator": n})
    return {"tags": tags, "total_nonfinite": total_c, "total_denominator": total_n, "missing_runs": missing,
            "supported": bool(total_c == 0 and not missing and rows), "per_run": rows}


def h5(root, units, b_boot):
    out = {}
    rng = np.random.default_rng(BOOT_SEED)
    for fam in H5_FAMILIES:
        tri, missing = [], []
        for u in units:
            mb = load_json(run_dir(root, u, "phyq_nomed") / "metrics.json")
            m2 = load_json(run_dir(root, u, "phyq_lsl_front") / f"metrics_extra_r2_{fam}.json")
            m3 = load_json(run_dir(root, u, f"phyq_lsl_front_r3_{fam}") / "metrics.json")
            if mb is None or m2 is None or m3 is None:
                missing.append("/".join(map(str, u)))
                continue
            base = cell(mb["test"], fam, "absolute", "-6")
            r2 = cell(m2, fam, "absolute", "-6")          # eval_only output is the test dict itself
            r3 = cell(m3["test"], fam, "absolute", "-6")
            tri.append((base, r2, r3))
        if not tri:
            out[fam] = {"status": "no data", "missing": missing}
            continue
        t = np.array(tri)
        g2, g3 = float((t[:, 1] - t[:, 0]).mean()), float((t[:, 2] - t[:, 0]).mean())
        boots = []
        for _ in range(b_boot):
            s = t[rng.integers(0, len(t), len(t))]
            den = (s[:, 2] - s[:, 0]).mean()
            if den > 0:
                boots.append((s[:, 1] - s[:, 0]).mean() / den)
        ratio = g2 / g3 if g3 > 0 else None
        out[fam] = {"n_units": len(tri), "missing": missing, "gain_r2": g2, "gain_r3": g3, "ratio": ratio,
                    "ratio_ci95": ([float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
                                   if len(boots) > 20 else None),
                    "bootstrap_share_estimable": len(boots) / b_boot,
                    "status": ("not estimable" if g3 <= 0 else
                               ("supported" if ratio >= H5_THRESHOLD else "not supported")),
                    "complete": not missing}
    return out


def exploratory_grid(root, units, tags):
    out = {}
    for tag in tags:
        vals = {}
        for u in units:
            m = load_json(run_dir(root, u, tag) / "metrics.json")
            if m is None:
                continue
            t = m["test"]
            for key in (METRIC, "macro_f1", "acc_nd"):
                vals.setdefault(f"clean|{key}", []).append(cell(t, "clean", None, None, key))
                for fam in FAMILIES:
                    for mode in MODES:
                        for snr in SNRS:
                            if fam in t["noise"] and mode in t["noise"][fam] and snr in t["noise"][fam][mode]:
                                vals.setdefault(f"{fam}|{mode}|{snr}|{key}", []).append(cell(t, fam, mode, snr, key))
        if vals:
            out[tag] = {k: {"mean": float(np.mean(v)), "n": len(v)} for k, v in vals.items()}
    return out


def markdown(rep) -> str:
    L = ["# Paper 2 preregistered analysis", "", f"Primary metric: `{METRIC}` (non-finite window = error).", ""]
    for key in ("H3_primary", "H3_secondary"):
        h = rep[key]
        L += [f"## {key}: {h['contrast']} — {'SUPPORTED' if h['supported'] else 'NOT supported'}", "",
              "| condition | n | mean diff | one-sided 95% LB | non-inferior |", "|---|---|---|---|---|"]
        for c, v in h["conditions"].items():
            md = "—" if v["mean_diff"] is None else f"{v['mean_diff']:.2f}"
            L.append(f"| {c} | {v['n_pairs']} | {md} | {v['one_sided_95_lower']:.2f} | {v['noninferior']} |")
        L.append("")
    L += ["## Holm family (6 contrasts, one-sided Wilcoxon)", "",
          "| contrast | n | mean diff | 95% CI | p | p_Holm | reject |", "|---|---|---|---|---|---|---|"]
    for k, v in rep["holm_family"].items():
        ci = "—" if v["ci95_two_sided"] is None else f"[{v['ci95_two_sided'][0]:.2f}, {v['ci95_two_sided'][1]:.2f}]"
        md = "—" if v["mean_diff"] is None else f"{v['mean_diff']:.2f}"
        L.append(f"| {k} | {v['n_pairs']} | {md} | {ci} | {v['p']:.4g} | {v['p_holm']:.4g} | {v['reject']} |")
    h = rep["H4_tierA"]
    L += ["", f"## H4 (Tier-A LSL arms): {h['total_nonfinite']}/{h['total_denominator']} non-finite, "
          f"missing runs {len(h['missing_runs'])} — {'SUPPORTED' if h['supported'] else 'NOT supported'}", "",
          "## H5", "", "| family | n | gain R2 | gain R3 | ratio | 95% CI | status |", "|---|---|---|---|---|---|---|"]
    for f, v in rep["H5"].items():
        if "gain_r2" not in v:
            L.append(f"| {f} | 0 | — | — | — | — | {v['status']} |")
            continue
        r = "—" if v["ratio"] is None else f"{v['ratio']:.2f}"
        ci = "—" if not v["ratio_ci95"] else f"[{v['ratio_ci95'][0]:.2f}, {v['ratio_ci95'][1]:.2f}]"
        L.append(f"| {f} | {v['n_units']} | {v['gain_r2']:.2f} | {v['gain_r3']:.2f} | {r} | {ci} | {v['status']} |")
    return "\n".join(L) + "\n"


def run(root: Path, b_boot=B_BOOT, units=None):
    units = units or tier_a_units()
    hu = h5_units(units)
    tags = ["phyq_nomed", "phyq_lsl_front", "phyq_lsl_all", "phyq_rc_imp", "phyq_linear", "noquad_lsl",
            "wdcnn", "wdcnn_lsl", "classbd", "classbd_lsl", "drsn_cw"]
    rep = {"root": str(root), "metric": METRIC, "bootstrap": {"B": b_boot, "seed": BOOT_SEED},
           "n_units_tierA": len(units),
           "H3_primary": h3(root, units, *PRIMARY, b_boot),
           "H3_secondary": h3(root, units, *SECONDARY, b_boot),
           "holm_family": holm_family(root, units, b_boot),
           "H4_tierA": h4(root, units, TIER_A_LSL),
           "H4_other_lsl_reported": h4(root, hu, OTHER_LSL),
           "H5": h5(root, hu, b_boot),
           "exploratory_pairs": {},
           "exploratory_grid": exploratory_grid(root, units, tags)}
    for a, b in EXPLORATORY_PAIRS:
        for fam, mode, snr in HOLM_CELLS + H3_CONDITIONS[1:]:
            rows, missing = paired_points(root, units, a, b, fam, mode, snr)
            if rows:
                d = np.array([x[1] - x[2] for x in rows])
                rep["exploratory_pairs"][f"{a} vs {b} | {fam}|{mode}|{snr}"] = {
                    "n_pairs": len(rows), "mean_diff": float(d.mean()), "median_diff": float(np.median(d))}
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/lod")
    ap.add_argument("--out", default="docs/paper2/results/analysis.json")
    ap.add_argument("--bootstrap", type=int, default=B_BOOT, help="testing only; the preregistered value is 2000")
    a = ap.parse_args()
    rep = run(Path(a.root), a.bootstrap)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    md = markdown(rep)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
