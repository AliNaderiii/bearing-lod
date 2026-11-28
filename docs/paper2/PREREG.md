# Preregistration: Learnable locally optimal score front-ends for bearing diagnosis

**Status:** Revised draft; freeze date must be entered when the run manifest and analysis code are committed, before any test evaluation.  
**Draft revision date:** 2026-11-28.  
**Authors:** Ali Naderi and Arash Rahmani.

## 1. Questions and confirmatory hypotheses

- **RQ1:** Which nonlinearity best detects weak cyclostationary fault signals in non-Gaussian noise?
- **RQ2:** Can a learnable score layer (LSL) approach the best fixed detector without material loss under Gaussian noise?
- **RQ3:** Does blind training generalize to unseen interference, and what does label-free noisy-healthy deployment calibration add?
- **RQ4:** Are gains backbone-agnostic?

**H1 (rate/inconsistency, replacing the zero-ARE claim):** For SαS noise with α<2, the unbounded energy detector is inconsistent at fixed signal amplitude. For off-diagonal square statistics, the proposed α-dependent consistency/rate statements in `THEORY_VERIFICATION.md` are tested in E0; the off-diagonal product-sum rate argument remains conjectural until proved. Bounded scores with nonzero local mean response have finite variance and √N separation under a suitable CLT.

**H2 (order):** Under SαS interference, score-before-band-pass outperforms post-band-pass clipping at validation-selected clip constant c. Report the fixed paper-1 setting c=9 separately. This is an empirical hypothesis; stable closure alone does not prove the ordering.

**H3 (Gaussian non-inferiority):** For PhyQ+LSL versus the matching square-law PhyQ baseline, the lower bound of the one-sided 95% paired window-bootstrap CI for mean macro-F1 difference (LSL minus baseline) exceeds −1.0 percentage point. Prespecified conditions: white noise, absolute SNR {clean, 0, −6, −10} dB, 34 task/seed pairs: CWRU 4 loads×3 seeds; IMS 3; NREL 3; SDUST 3; PU 5 folds×2 seeds; art2real 3. Report accuracy too. Also report Linear+LSL against Linear under these conditions as a secondary non-inferiority analysis.

**H4 (finite outputs):** LSL models have zero non-finite outputs. Denominator is the exact number of evaluated windows × noise families × SNR conditions per run; report non-finite count/denominator for each run and aggregate, including failed evaluations.

**H5 (deployment calibration):** On the restricted H5 tasks (PhyQ+LSL, CWRU 4 loads×3 seeds, SDUST and art2real; three confirmatory noise families), post-hoc R2 calibration of g alone with the backbone frozen captures at least 80% of the positive macro-F1 improvement of R3 over the no-LSL baseline for the same task/family. If R3 improvement is non-positive, H5 is not estimable, not redefined. R2 fits g by minimizing sliced-Wasserstein distance between channel-wise distributions of transformed, target-corrupted healthy calibration windows and transformed clean healthy training windows observed by the R1 model. Only LSL parameters update; backbone and all other parameters remain frozen. This is deployment adaptation to the healthy-signal-plus-interference distribution, not a pure estimate of the interference score. Distribution shift to the frozen backbone is a stated risk; a failed R2 result is reported as such. Calibration uses ≤2,000 healthy training-split windows, a seed distinct from validation and test, and no test data or labels.

## 2. Noise, SNR, and calibration protocol

### Noise grids

- SαS: α∈{1.0, 1.5, 1.8}; α=2 is the Gaussian limit. Simulator-only additions: α∈{0.8,1.2}.
- Middleton Class-A: A∈{0.01,0.1,1.0} × Γ∈{0.01,0.1}. Main real-data table: (A=0.1, Γ=0.01); remaining cells simulator/supplement.
- Student-t: ν∈{1.5,3,5}; ν=1.5 has infinite variance and uses G-SNR only.
- Legacy: Bernoulli–Gaussian impulsive, pink, and provenance-tracked recorded noise from the healthy NREL gearbox (`phyq/data/noise_bank.py`).

### G-SNR

For each generated noise window and channel, `S0=exp(mean_t(log(|n_t|+1e-30)))`, `C_g=exp(γ_Euler)`, and normalize so `2*C_g*S0²=1`. Scale by `sqrt(P_ref/10^(G-SNR/10))`. `P_ref` is training-clean power in absolute mode and clean window power in relative mode. Absolute mode is primary; relative mode secondary. Config key: `eval.snr_convention: power|gsnr`, default `power`. Main real-data grid: 10 noise families × `{0,−6,−10}` dB × `{absolute,relative}` plus clean (61 conditions): white, pink, Bernoulli–Gaussian impulsive, SαS α={1.0,1.5,1.8}, Class-A (0.1,0.01), and Student-t ν={1.5,3,5}. Absolute mode remains primary and relative secondary. Simulator and one designated real task use −10…10 dB in 2-dB steps. Remaining Class-A cells, recorded noise, and full SNR curves are later `eval_only` analyses on designated tasks/checkpoints. Log achieved empirical G-SNR per cell. Unit test: Gaussian G-SNR normalization agrees with power normalization within 3% on average. Existing noise kinds must remain bit-identical.

### Calibration regimes (distinct; no test leakage)

- **R1, blind confirmatory generalisation:** end-to-end LSL training with white-only or white+impacts training. Test family is never used in training or calibration.
- **R2, label-free deployment calibration:** fit g using unlabelled healthy training-split windows corrupted with the target interference family. Use a calibration noise seed distinct from validation and test. Cap at 2,000 windows per dataset; for PU, use healthy bearings within the training fold. Never use test windows or labels.
- **R3, upper reference:** end-to-end supervised training in the same target noise family. Used only as H5's reference, not as evidence of blind generalization.

Describe R2 as deployment calibration using healthy data from the noisy plant, not clean-only calibration.

## 3. Models, comparisons, and evaluation tiers

Primary model contrasts: PhyQ+LSL-front vs retrained `phyq_nomed`; LSL-all as placement ablation; and Linear+LSL vs Linear. `noquad_lsl` is the prespecified quadratic-versus-linear score-front ablation in Tier A. Include `phyq_rc_imp` (the RC+IA configuration in `configs/experiments/robust_full.yaml`) as an attributed paper-1 baseline, not a novel method. Post-filter clip c is validation-selected and c=9 is reported for continuity. WDCNN±LSL, ClassBD±LSL, and DRSN-CW on CWRU (four loads×three seeds) are Tier B generality analyses; SDUST/art2real extensions and width-matched controls are exploratory/feasibility permitting.

**Tier A confirmatory budget:** 6 model conditions × 34 task/seed runs = 204 runs: retrained `phyq_nomed`, `phyq_lsl_front`, `phyq_lsl_all`, `phyq_rc_imp`, linear twin, `noquad_lsl`. Use seeds 0,1,2; PU folds use seeds 0,1. Set `save_checkpoint: true` for all paper-2 training; evaluate all noise families from checkpoints via an eval-only path without retraining. A paper-1-results-based GTX 1650 projection (including evaluation) is approximately 96 GPU-hours for Tier A, with estimated LSL overheads of +15% for front placement and +30% for all placement. Tier B adds about 14 hours; R3 adds about 9 hours per family (about 26 hours for three). Working total is about 136 GPU-hours (approximately six continuous days), with ±15% uncertainty; no tier reduction is planned. The measured 45.1-minute timing suite is a smoke/throughput check, while the 63–82.5-hour estimate from `estimate_time.py` applies to paper-1 suites and is not the paper-2 estimate. Record source metrics, projection, and eventual measured LSL overhead in `RUN_MANIFEST.csv`.

## 4. E0 theory and detector-level experiments

1. Reproduce the energy `Σx_i²`, off-diagonal `Σx_i x_{i+1}`, and Huber-score off-diagonal comparisons at α∈{1.0,1.5}, N∈{256,1024,4096}, θ=0.5, 300 trials per hypothesis; use independent recorded signal/noise seeds and stratified two-sample bootstrap 95% CIs for AUC (resampling H0 and H1 windows independently). Include α=1.8 and Gaussian controls as supporting cells. Save the full JSON, not only the plotted table. Script: `scripts/e0_heavytail.py`.
2. Estimate detector-level efficacy/deflection for `BP → clipped square` versus `Huber → BP → square` across the SαS grid, with clip c selected on validation and c=9 fixed comparison. Include Monte-Carlo uncertainty and publish the exact scale/normalization convention. This supports H2 but is not a proof.
3. Report the existing detector-level AUC/prominence pilot only as exploratory, with explicit seeds and sample sizes.

## 5. Data, endpoints, and statistical analysis

Preserve the repository's leakage-controlled bearing-, experiment-, and chronology-disjoint splits. No test data inform normalization, score fitting, thresholds, early stopping, or hyperparameter selection. Primary endpoint is test macro-F1; always report accuracy, task-level results, and per-class recall. Secondary endpoints: balanced accuracy; AUC only when a binary detection endpoint is defined; non-finite counts/denominators; simulator fault-frequency/SES prominence; parameters, latency, and peak memory.

For H3, use paired window bootstrap CIs within each of the 34 task/seed pairs and aggregate task/seed differences as prespecified; no Wilcoxon at n=3 per task. For the confirmatory Holm family, compare **PhyQ+LSL vs PhyQ** and **Linear+LSL vs Linear** under (a) SαS α=1.0 at −6 dB G-SNR, (b) SαS α=1.5 at −6 dB G-SNR, and (c) Class-A A=0.1, Γ=0.01 at −6 dB. Apply Wilcoxon signed-rank over the 34 task/seed pairs, with Holm correction within this six-contrast family. All other analyses are exploratory and labelled. Also provide paired window-bootstrap CIs and McNemar where applicable. Report effect sizes, uncertainty, all null/negative outcomes, and non-finite outputs.

## 6. Stopping, reproducibility, and provenance

Use fixed seeds and configured epoch/patience stopping; no optional stopping or test-driven seed additions. Paired comparison arms must use the same `cuda_safe` level; run `python scripts/check_paired_cuda_safe.py --root results/lod` before paired analysis; analysis must flag any task/seed pair with mismatched levels. If any paper-2 model faults at level 0 in smoke testing, set level 1 for the entire paper-2 suite, not per-run fallback, and record it in the manifest. A technical rerun repeats the same seed/config only and logs the failure. Missing/infeasible cells remain missing with reason; no favorable substitutions. Before any test evaluation, commit `docs/paper2/RUN_MANIFEST.csv` containing planned cells, seeds, data/split IDs, noise/calibration seeds, config hashes, and analysis versions. Commit its SHA-256 in the preregistration or an accompanying manifest-hash file. Freeze this document's date at that commit. Every number must trace to raw results in `docs/paper2/NUMBER_PROVENANCE.md`; preserve metrics, predictions, logs, noise seeds, and revision identifiers.
