#!/usr/bin/env python
"""E0 consistency/rate and detector-order simulations.

Example: python scripts/e0_heavytail.py --trials 300 --seed 41 --noise-seed 9041
Uses independent, explicitly recorded signal and noise RNG streams; bootstrap CIs are
stratified by H0/H1 trial group. No post-hoc AUC direction flipping is performed.
"""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys
from pathlib import Path
import numpy as np
from scipy.signal import firwin, lfilter
from scipy.stats import rankdata

sys_path_root = str(Path(__file__).resolve().parents[1])
if sys_path_root not in sys.path: sys.path.insert(0, sys_path_root)
from scripts.lod_prototype import sas_cms


def auc_ci(pos, neg, rng, n_boot=2000):
    vals = np.concatenate([pos, neg])
    ranks = rankdata(vals, method="average")
    m = len(pos)
    point = float((ranks[:m].sum() - m * (m + 1) / 2) / (m * len(neg)))
    boot = np.empty(n_boot)
    for b in range(n_boot):
        p = pos[rng.integers(0, m, m)]
        q = neg[rng.integers(0, len(neg), len(neg))]
        v = np.concatenate([p, q])
        rr = rankdata(v, method="average")
        boot[b] = (rr[:m].sum() - m * (m + 1) / 2) / (m * len(neg))
    return point, [float(x) for x in np.quantile(boot, [0.025, 0.975])]


def _ar_signal(rng, trials, n):
    s = rng.standard_normal((trials, n))
    for t in range(1, n):
        s[:, t] = 0.8 * s[:, t - 1] + np.sqrt(1 - 0.8**2) * s[:, t]
    return s


def _order_signal(rng, trials, n):
    t = np.arange(n)[None, :]
    fc = rng.uniform(0.12, 0.20, (trials, 1))
    fm = fc / rng.integers(20, 40, (trials, 1))
    pc = rng.uniform(0, 2*np.pi, (trials, 1))
    pm = rng.uniform(0, 2*np.pi, (trials, 1))
    depth = rng.uniform(0.3, 0.7, (trials, 1))
    return ((1 + depth*np.cos(2*np.pi*fm*t + pm))*np.cos(2*np.pi*fc*t + pc)).astype(np.float64)


def _gpower_unit(n):
    cg = np.exp(0.5772156649015329)
    s0 = np.exp(np.log(np.abs(n) + 1e-300).mean(axis=-1, keepdims=True))
    return n / np.sqrt(2*cg*s0*s0)


def _make_detection_samples(alpha, trials, seed, noise_seed, n=2048, theta=0.5, gsnr_db=-6):
    srng = np.random.default_rng(seed)
    nrng = np.random.default_rng(noise_seed)
    s = _order_signal(srng, trials, n)
    p_signal = theta**2 * np.mean(s*s, axis=-1, keepdims=True)
    noise_power = p_signal / (10**(gsnr_db/10))
    n0 = _gpower_unit(sas_cms((trials, n), alpha, nrng)) * np.sqrt(noise_power)
    n1 = _gpower_unit(sas_cms((trials, n), alpha, nrng)) * np.sqrt(noise_power)
    return n0, n1 + theta*s


def _detector_order(alpha, trials, seed, noise_seed, n_boot, c_grid=(1., 3., 5., 9., 15., 30.)):
    """Validation-select post-filter clip c; compare it with Huber-before-BP square law."""
    n, theta, gsnr_db = 2048, 0.5, -6.0
    h = firwin(31, [0.10, 0.24], fs=1.0, pass_zero=False, window="hann")

    def stats(x):
        # Huber is estimated and applied independently per window, before filtering.
        med = np.median(x, axis=1, keepdims=True)
        scale = 1.4826*np.median(np.abs(x-med), axis=1, keepdims=True) + 1e-12
        pre = lfilter(h, [1.0], np.clip((x-med)/scale, -1.5, 1.5), axis=-1)
        huber = np.sum(pre*pre, axis=-1)
        y = lfilter(h, [1.0], x, axis=-1)
        s2 = np.median(y*y, axis=-1, keepdims=True)/0.4549 + 1e-12
        post = {float(c): np.sum(np.minimum(y*y, float(c)*s2), axis=-1) for c in c_grid}
        return huber, post

    nv = max(100, trials//2)
    v0, v1 = _make_detection_samples(alpha, nv, seed+17001, noise_seed+27001, n, theta, gsnr_db)
    vh0, vp0 = stats(v0); vh1, vp1 = stats(v1)
    val_auc = {c: auc_ci(vp1[c], vp0[c], np.random.default_rng(seed+int(c*100)), n_boot=200)[0]
               for c in c_grid}
    c_selected = max(c_grid, key=lambda c: (val_auc[float(c)], -float(c)))

    t0, t1 = _make_detection_samples(alpha, trials, seed+37001, noise_seed+47001, n, theta, gsnr_db)
    th0, tp0 = stats(t0); th1, tp1 = stats(t1)
    hub_auc, hub_ci = auc_ci(th1, th0, np.random.default_rng(seed+57001), n_boot)
    clip_auc, clip_ci = auc_ci(tp1[float(c_selected)], tp0[float(c_selected)],
                               np.random.default_rng(seed+67001), n_boot)
    c9_auc, c9_ci = auc_ci(tp1[9.0], tp0[9.0], np.random.default_rng(seed+77001), n_boot)
    deflection = lambda p, q: float((np.mean(p)-np.mean(q))/(np.std(q, ddof=1)+1e-30))
    return {"alpha":alpha,"n_samples":n,"trials_per_hypothesis":trials,"theta":theta,"gsnr_db":gsnr_db,
            "bandpass_fir_taps":31,"bandpass_cycles_per_sample":[0.10,0.24],"huber_k":1.5,
            "validation_trials_per_hypothesis":nv,"validation_seed":seed+17001,"validation_noise_seed":noise_seed+27001,
            "clip_c_grid":[float(c) for c in c_grid],"validation_auc_by_c":{str(c):val_auc[float(c)] for c in c_grid},
            "selected_clip_c":float(c_selected),"huber_pre_bp":{"auc":hub_auc,"ci95":hub_ci,"deflection":deflection(th1,th0)},
            "post_bp_clip_selected":{"auc":clip_auc,"ci95":clip_ci,
                "deflection":deflection(tp1[float(c_selected)],tp0[float(c_selected)])},
            "post_bp_clip_c9":{"auc":c9_auc,"ci95":c9_ci,"deflection":deflection(tp1[9.0],tp0[9.0])}}


def run(trials=300, seed=41, noise_seed=9041, theta=0.5, alphas=(1.0, 1.5, 1.8, 2.0),
        lengths=(256, 1024, 4096), n_boot=2000):
    srng = np.random.default_rng(seed)
    nrng = np.random.default_rng(noise_seed)
    rows=[]
    for alpha in alphas:
        for n in lengths:
            s = _ar_signal(srng, trials, n)
            noise0 = sas_cms((trials,n), alpha, nrng)
            noise1 = sas_cms((trials,n), alpha, nrng)
            x0, x1 = noise0, noise1 + theta*s
            def stats(x):
                med=np.median(x,axis=1,keepdims=True)
                scale=1.4826*np.median(np.abs(x-med),axis=1,keepdims=True)+1e-12
                h=np.clip((x-med)/scale,-1.5,1.5)
                return {"energy":np.sum(x*x,axis=1),
                        "offdiag":np.sum(x[:,:-1]*x[:,1:],axis=1),
                        "huber_offdiag":np.sum(h[:,:-1]*h[:,1:],axis=1)}
            a,b=stats(x1),stats(x0)
            for method in a:
                rng=np.random.default_rng(seed + int(alpha*1000) + n + len(method))
                auc,ci=auc_ci(a[method],b[method],rng,n_boot=n_boot)
                rows.append({"alpha":alpha,"n":n,"trials_per_hypothesis":trials,"theta":theta,
                             "method":method,"auc":auc,"ci95_stratified":ci})
    order_rows = [_detector_order(a, trials, seed, noise_seed, n_boot) for a in alphas if a < 2.0]
    return {"seed":seed,"noise_seed":noise_seed,"theta":theta,"trials_per_hypothesis":trials,
            "signal":"unit-variance AR(1), rho=0.8 for rates; random-phase AM carrier for order comparison",
            "stable_parameterization":"CMS symmetric, characteristic function exp(-|t|^alpha)",
            "auc_direction":"larger statistic favors H1; no post-hoc flipping",
            "rows":rows,"detector_order_rows":order_rows}

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--trials',type=int,default=300)
    p.add_argument('--seed',type=int,default=41)
    p.add_argument('--noise-seed',type=int,default=9041)
    p.add_argument('--theta',type=float,default=0.5)
    p.add_argument('--alphas',type=float,nargs='+',default=[1.0,1.5,1.8,2.0])
    p.add_argument('--lengths',type=int,nargs='+',default=[256,1024,4096])
    p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--base-git-sha',default=None,help='known clean base revision when this checkout has no remote/history')
    p.add_argument('--out',default='results/lod_pilot/e0_heavytail_v2.json')
    a=p.parse_args(); args=vars(a); out=Path(args.pop('out'))
    try:
        revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
        dirty=bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip())
    except Exception:
        revision='unavailable'; dirty=None
    if a.base_git_sha: revision=a.base_git_sha
    result=run(a.trials,a.seed,a.noise_seed,a.theta,tuple(a.alphas),tuple(a.lengths),a.bootstrap)
    result['git_sha']=revision; result['working_tree_dirty']=dirty
    result['code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result['arguments']={**args,'out':str(out)}
    out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2)); print(out)
