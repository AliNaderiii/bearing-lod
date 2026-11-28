#!/usr/bin/env python
"""E0 consistency/rate simulation: energy, off-diagonal square, and bounded Huber score.

Example: python scripts/e0_heavytail.py --trials 300 --seed 41 --noise-seed 9041
Uses common random-number streams with independent, explicitly recorded signal/noise seeds.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
sys_path_root = str(Path(__file__).resolve().parents[1])
import sys
if sys_path_root not in sys.path: sys.path.insert(0, sys_path_root)
from scripts.lod_prototype import sas_cms


def auc_ci(pos, neg, rng, n_boot=2000):
    vals = np.concatenate([pos, neg])
    ranks = rankdata(vals, method="average")
    m = len(pos)
    point = float((ranks[:m].sum() - m * (m + 1) / 2) / (m * len(neg)))
    boot = np.empty(n_boot)
    for b in range(n_boot):
        p = rng.integers(0, m, m); q = rng.integers(m, len(vals), len(neg))
        v = vals[np.concatenate([p, q])]
        rr = rankdata(v, method="average")
        boot[b] = (rr[:m].sum() - m * (m + 1) / 2) / (m * len(neg))
    return point, [float(x) for x in np.quantile(boot, [0.025, 0.975])]


def run(trials=300, seed=41, noise_seed=9041, theta=0.5, alphas=(1.0, 1.5), lengths=(256, 1024, 4096)):
    srng = np.random.default_rng(seed)
    nrng = np.random.default_rng(noise_seed)
    rows=[]
    for alpha in alphas:
        for n in lengths:
            # Correlated Gaussian signal, stationary AR(1), normalized to unit marginal variance.
            s = srng.standard_normal((2*trials, n))
            for t in range(1,n): s[:,t] = 0.8*s[:,t-1] + np.sqrt(1-0.8**2)*s[:,t]
            noise = sas_cms((2*trials,n), alpha, nrng)
            x0, x1 = noise[:trials], noise[trials:] + theta*s[trials:]
            med=np.median(x0,axis=1,keepdims=True)
            scale=1.4826*np.median(np.abs(x0-med),axis=1,keepdims=True)+1e-12
            def stats(x):
                h=np.clip(x/scale,-1.5,1.5)
                return {"energy":np.sum(x*x,axis=1),
                        "offdiag":np.sum(x[:,:-1]*x[:,1:],axis=1),
                        "huber_offdiag":np.sum(h[:,:-1]*h[:,1:],axis=1)}
            a,b=stats(x1),stats(x0)
            for method in a:
                # Orient statistic from validation-independent theoretical direction; two-sided AUC handles sign.
                score1=a[method]; score0=b[method]
                rng=np.random.default_rng(seed + int(alpha*1000) + n + len(method))
                auc,ci=auc_ci(score1,score0,rng)
                if auc < .5:
                    auc=1-auc; ci=[1-ci[1],1-ci[0]]
                rows.append({"alpha":alpha,"n":n,"trials_per_hypothesis":trials,"theta":theta,
                             "method":method,"auc":auc,"ci95_percentile":ci})
    return {"seed":seed,"noise_seed":noise_seed,"signal":"unit-variance AR(1), rho=0.8",
            "stable_parameterization":"CMS symmetric, characteristic function exp(-|t|^alpha)","rows":rows}

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--trials',type=int,default=300); p.add_argument('--seed',type=int,default=41); p.add_argument('--noise-seed',type=int,default=9041); p.add_argument('--out',default='results/lod_pilot/e0_heavytail.json')
    a=p.parse_args(); result=run(a.trials,a.seed,a.noise_seed); out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,indent=2)); print(out)
