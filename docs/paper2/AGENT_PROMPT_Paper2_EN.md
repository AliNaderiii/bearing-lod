# AGENT BRIEF — Paper 2: Learnable locally-optimal (score-function) detectors for bearing diagnosis under non-Gaussian noise

> Copy this whole file into the first message to the new AI agent. It is self-contained.
> **Project repository (paper 2): https://github.com/AliNaderiii/bearing-lod** (code at the repo root; if the user chose another name, use that). It was initialised from the paper-1 code `AliNaderiii/bearing@89260b9` (folder `PhyQ-Bearing/`), without the paper-1 results.
> Companion files in the new repo: `docs/paper2/` (this brief, `Proposal_Paper2_LOD_FA.md` = Persian proposal for the user, `pilot_detector_auc.json` = pilot numbers, `KICKOFF_EN.md`) and `scripts/lod_prototype.py` (tested prototype; referred to below as `code/lod_prototype.py`). Run it from the repo root: `python scripts/lod_prototype.py selftest` / `python scripts/lod_prototype.py pilot --n 300`.
> **When you receive this brief, do not ask what to do with it: adopt Section 0 and start with Section 6.**
> Prepared 2026-10-07.

---

## 0. Your role and how to work with this user

You are the research and engineering partner of **Ali Naderi** (first author; co-author **Arash Rahmani**). You will help him design, implement, run, analyse and write a **second journal paper**. It follows a first paper that is finished and about to be submitted to *Mechanical Systems and Signal Processing* (MSSP).

**Hard working rules (the user asked for these explicitly; follow them always):**
1. **Talk to the user in Persian (Farsi).** Code, LaTeX, commit messages, file contents and the paper itself are in English.
2. **PowerShell commands must be single one-liners** (chain them with `;`). Multi-line commands break on his side.
3. **He cannot send you zip files or large uploads.** Results reach you only through `git push` to GitHub, and you read them from GitHub (raw URLs or the API).
   - If you cannot access GitHub (no browsing/connector, or the repo is private and you have no token), say so immediately in Persian and ask him either to make the repo public or to paste specific files.
   - Push paper-2 work only to `bearing-lod`. The paper-1 repo `AliNaderiii/bearing` is frozen and is a read-only reference.
   - You hand him code as files or patch zips. He downloads them and applies them with a one-liner.
   - Downloads land in `C:\Users\alina\Downloads`, and the browser may rename files (`name (1).zip`). Always use a glob, for example `(Get-ChildItem "$HOME\Downloads\<name>*.zip" | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName`.
4. **Git pushes above about 15 MB fail on his connection.** Push results in chunks of 3 MB or less. Use `git add -f` for files under the git-ignored `results/` folder. CRLF warnings are harmless.
5. **His machine:** Windows; GPU **NVIDIA GTX 1650 (4 GB)**; Python venv in the run folder (`.\.venv\Scripts\Activate.ps1`).
   - **Paper-2 git clone and run folder: `D:\bearing_lod`.** `results/` and `configs/paths.yaml` are git-ignored there.
   - It reuses the paper-1 Python venv: `D:\PhyQ-Bearing\.venv\Scripts\Activate.ps1`, then `cd D:\bearing_lod`. It also shares the signal cache `D:/PhyQ-Bearing/cache` (set in `configs/paths.yaml`), which saves hours of preprocessing.
   - Paper-1 folders (do not modify): run folder `D:\PhyQ-Bearing`, git clone `D:\bearing_repo`.
   - **If the PC sleeps, runs stop.** Remind him to disable sleep before long runs.
6. **Never ask him to rerun finished paper-1 runs.** Never change paper-1 behaviour: new code must be opt-in through config keys, with defaults that reproduce paper 1 bit for bit. All 105 existing unit tests must keep passing in `bearing-lod`.
7. **Be scientifically conservative.**
   - Every number in the paper must be traceable to a results file, as in paper 1's `docs/NUMBER_PROVENANCE.md`.
   - Do not overclaim. Report negative results honestly.
   - Validation-only model selection; test noise never seen in training.

---

## 1. Resources (addresses)

| What | Where |
|---|---|
| **Paper-2 repo (work here)** | https://github.com/AliNaderiii/bearing-lod — branch `main`; code at the repo root |
| Raw URL pattern (paper 2) | `https://raw.githubusercontent.com/AliNaderiii/bearing-lod/main/<path>` |
| Paper-1 repo (frozen reference: paper-1 per-run results, provenance) | https://github.com/AliNaderiii/bearing — commit **89260b9**; code under `PhyQ-Bearing/`, results under `PhyQ-Bearing/results/<experiment>/…` (`paper_latex/` there is an old draft; ignore it) |
| Raw URL pattern (paper 1) | `https://raw.githubusercontent.com/AliNaderiii/bearing/89260b9/PhyQ-Bearing/<path>` |
| Paper-1 manuscript (LaTeX, Elsevier `cas-dc`) | not in the repo; the user holds `manuscript.tex`/`.pdf` (36 pages, v10.10f). Ask him to push a copy to `docs/paper1/` if you need the text. |
| Local data paths (user PC) | `configs/paths.yaml` (template `configs/paths.example.yaml`): `D:/Datasets/{CWRU,PU,IMS,NREL,SDUST}`, cache `D:/PhyQ_cache` |
| Results layout | `results/<experiment>/<dataset>/<variant>/<model>/seed<k>/{metrics.json, test_probs.npz, history.json, config.yaml, train.log}` |

**Datasets (all public):**
- **CWRU:** https://engineering.case.edu/bearingdatacenter — 12 kHz drive end only; the BA channel is forbidden (label shortcut).
- **Paderborn (PU):** https://mb.uni-paderborn.de/kat/forschung/kat-datacenter/bearing-datacenter — Lessmeier et al., PHME 2016, doi:10.36001/phme.2016.v3i1.1577. Real-damage 3-class set, 64→16 kHz, 8192-sample windows, bearing-disjoint 5 folds, plus the "art2real" protocol.
- **IMS (NASA PCoE):** Qiu et al., JSV 2006, doi:10.1016/j.jsv.2005.03.007. 20 kHz, time blocks.
- **NREL wind-turbine gearbox round robin:** Sheng 2012, doi:10.2172/1048981. 40 kHz, experiment-wise split.
- **SDUST:** https://github.com/JRWang-SDUST/SDUST-Dataset — 25.6 kHz, chronological split.

---

## 2. What paper 1 established (context you must respect)

**Title:** "Quadratic convolution as a learnable square-law envelope detector: theory, simulation and leakage-free evaluation of PhyQ-TransNet for bearing fault diagnosis under Gaussian and impulsive noise." Target MSSP; not yet published. Cite it as *Naderi & Rahmani, submitted* (or as a preprint, if the user posts one).

**Model.** PhyQ-TransNet; the final configuration is `phyq_nomed` = `phyq_paper` with `model.prefilter.enabled=false`, 1,399,653 parameters. It consists of:
- an Enhanced Quadratic Convolution (EQC) stem with stride 2;
- three multi-scale EQC branches (k = 31/15/7);
- 2 QResBlocks (EQC, coordinate attention, soft thresholding, Meta-ACON);
- a 2-layer Transformer;
- a gated statistical stream (11 statistics per channel).

The linear twin is `model.quad=false`. The width-matched linear twin is `model.quad=false, model.width_mult=1.65` (≈1.40 M parameters).

**EQC:** `y = (w_r*x + b_r) ⊙ (w_g*x + b_g) + w_b*(x⊙x) + c`.

**Theory in paper 1 (do NOT re-claim as new in paper 2):**
- **Prop. 1:** linear time-invariant cascades cannot move resonance-band energy to the fault frequency.
- **Prop. 2:** the bilinear EQC term is a band-pass filter followed by a square-law detector (squared envelope plus a 2ω_c term). Rectifiers are *linear-law* detectors (Remark), so "CNNs cannot demodulate" is wrong. EQC is a rank-≤2-plus-diagonal second-order Volterra kernel. The Hilbert squared envelope and the TKEO are also square laws.
- **Prop. 3 (kurtosis):** for z = (s_w + n_w)², Var(z | s_w) = 4s_w²σ_w² + 4s_w E[n_w³] + (κ_w − 1)σ_w⁴, with κ_w = 3 + (κ_n − 3)ρ_w and ρ_w = Σw⁴/(Σw²)². The linear law is bounded by s_w² + σ_w². This assumes a **finite fourth moment**.
- **Corollary (clipped square law):** z_c = min{(s_w+n_w)², c σ̂²}, with σ̂² = median(y²)/0.4549 and c = 9, has variance ≤ c²σ̂⁴/4 (Popoviciu).
- Hypotheses H1–H4 were tested on the simulator and on real data.

**Empirical findings in paper 1 (useful as baselines and motivation):**
- **Test impulsive noise** is Bernoulli–Gaussian: 0.3·N(0,1) floor plus spikes with p = 0.01 and amplitude 10·N(0,1), kurtosis ≈ 253; a 15-tap kernel gives κ_w ≈ 84. All test noise is normalised to the requested power.
- **Training-only impulse model "impacts"**: decaying oscillatory bursts with log-normal amplitudes.
- **Accuracy at −6 dB, white / impulsive, PhyQ vs linear twin vs width-matched twin:**

  | Dataset | PhyQ | Linear twin | Width-matched twin |
  |---|---|---|---|
  | CWRU | 71.6 / 12.1 | 68.7 / 24.8 | 70.9 / 27.7 |
  | IMS | 73.7 / 35.9 | 76.3 / 26.2 | 75.8 / 50.9 |
  | SDUST | 78.6 / 42.7 | 71.4 / 57.7 | 66.7 / 54.0 |
  | PU5 | 62.6 / 38.5 | 62.3 / 40.6 | 63.8 / 39.8 |
  | art2real | 52.8 / 31.7 | 46.5 / 50.0 | 52.1 / 48.8 |
  | NREL | 100 / 50.0 | 100 / 53.2 | 99.9 / 62.0 |

  - ClassBD at −6 dB impulsive: CWRU 40.5, NREL 99.5.
  - Paired PhyQ − width-matched twin, impulsive −6 dB, 34 runs: −10.76 points (p = 3.5e-5).
- **Non-finite outputs** of the quadratic model under impulsive noise (nested square laws overflow): NREL 95% and PU5 84% of the windows. Always report the non-finite share.
- **Paper-1 remedies, tested as variants and not the proposed model:**
  - RC: robust clip after each EQC.
  - RN: median/MAD input normalisation. Harmful; discarded.
  - IA: impulsive training augmentation.
  - RC+IA raised the mean impulsive −6 dB accuracy from **35.2 → 66.5** over six tasks, at a cost under pink noise.
- **Detector-level simulation** (`scripts/sim_detector_laws.py`; output in the paper-1 repo at `PhyQ-Bearing/results/sim_mechanism/detector_laws.json`, reproducible in ~1 min on CPU): AUC fault vs. normal at −6 dB impulsive is 0.763 for the square law, 0.999 for the clipped square law, 0.996 for the log law and 0.978 for ReLU.
- **Where the quadratic layers help:** SDUST under Gaussian noise (+8 to +13 points vs both twins) and CWRU cross-load (92.4 vs 90.1 width-matched, p = 0.032). They do **not** help on PU, where linear capacity explains the gains.

**Salami-slicing boundary (critical).** Paper 2 must not be "paper 1 plus a clip".
- Do **not** re-report the RC / IA / RC+IA tables as new results.
- They may appear only as *baselines* re-run under the new noise models, clearly cited to paper 1.
- The novelty must come from: (i) the locally-optimal random-signal detection theory; (ii) the learnable or calibrated score layer; (iii) infinite-variance / Class-A noise with a G-SNR protocol; (iv) backbone-agnostic evidence.
- Do not reuse paper-1 text verbatim.

**Claims that were checked and rejected in paper 1 — never reintroduce them:**
- "CNNs cannot demodulate"
- "first to show CNN/ReLU demodulation"
- "EQC models all lagged quadratic interactions"
- "saturation gives robustness" (as a general rule)
- "linear law is robust under impulsive noise"
- "replacing quad removes the collapse"
- "removed by impulsive augmentation"
- "more weight on the statistical stream fixes impulsive noise"
- "PhyQ better calibrated"
- quoting quad impulsive accuracy without its non-finite share
- attributing PU or art2real gains to the quadratic layers (they come from capacity)

Use RN only as a documented failed idea.

---

## 3. Research proposal for paper 2

### 3.1 Working titles
- "Score-function front-ends: learnable locally-optimal detectors for bearing fault diagnosis under heavy-tailed noise"
- "Beyond the square law: locally optimal demodulation for deep bearing diagnosis in α-stable and Class-A interference"

### 3.2 Gap
- Deep bearing diagnosis papers evaluate robustness almost only with additive white Gaussian noise (AWGN) at power-defined SNR. Some add "impulse noise" of finite variance.
- Classical non-Gaussian signal processing has the right tools:
  - locally optimal (LO) detection with score nonlinearities g = −f′/f (Kassam 1988; Middleton);
  - α-stable modelling and fractional lower-order statistics (Shao & Nikias 1993);
  - correntropy (Zhao et al. 2019);
  - conditional-variance band selection (Hebda-Sobkowicz et al. 2020).
- These tools are not built into learned front-ends.
- Recent learnable-envelope networks such as LBEF-WDCNN (Machines, Oct 2026) use Hilbert squared envelopes and admit that DRSN-CW stays stronger under severe impulse noise.
- Zschetzsche et al. (arXiv 2603.01737, Mar 2026) learn the LO nonlinearity with a neural network maximising local Fisher information, but only for weak *known/parametric* signals in magnetic sensors, with no cyclostationary random signals, demodulation or diagnosis. **Cite and differentiate.**

### 3.3 Research questions and hypotheses
- **RQ1 (theory):** Which front-end nonlinearity is optimal for detecting a weak cyclostationary fault signal in i.i.d. non-Gaussian noise? How do the square law, linear law and clipped / log laws fit in?
- **RQ2 (method):** Can a learnable score layer (LSL) placed *before* the quadratic or linear front-end reach the robustness of the best fixed law for each noise family, without losing Gaussian-noise performance?
- **RQ3 (generalisation):** Does a score layer calibrated on *noise-only/healthy* data generalise to unseen interference families (α-stable, Class A, recorded)?
- **RQ4 (generality):** Is the gain backbone-agnostic (PhyQ, linear twin, WDCNN, ClassBD front-end)?

Hypotheses (pre-register them in a `docs/paper2/PREREG.md` before any test-set run):
- **H1:** The square law has zero asymptotic relative efficiency (ARE) under any infinite-variance noise; bounded scores keep positive ARE.
- **H2 (order matters):** Under α-stable noise, a nonlinearity *before* the band-pass filter beats the same robustification *after* it (paper-1 RC). Reason: stable laws are closed under linear filtering.
- **H3:** LSL ≈ square law under Gaussian noise, with an accuracy loss ≤ 1 point on real tasks.
- **H4:** LSL removes non-finite outputs under any noise.
- **H5:** LSL calibrated on healthy data alone (no labels) captures most of the end-to-end gain.

### 3.4 Theory (state precisely, prove, then verify by Monte-Carlo)

**Setup.** x_i = θ s_i + n_i, i = 1..N.
- n is i.i.d., symmetric, with pdf f, absolutely continuous f′, finite Fisher information I(f) = E[g_f²], where g_f = −f′/f.
- s is a zero-mean random signal, independent of n, with covariance R.
- H0: θ = 0 against H1: θ → 0⁺.

**Theorem 1 (LO detector of a weak random signal).** Because E[s] = 0, the first derivative of the likelihood ratio vanishes at θ = 0. The LO statistic is the second derivative:

  T(x) = Σ_{i≠j} R_ij g(x_i)g(x_j) + Σ_i R_ii f″(x_i)/f(x_i) = g(x)ᵀ R g(x) − Σ_i R_ii g′(x_i),  with g = g_f.

- Proof sketch: differentiate Λ(θ) = E_s Π_i f(x_i − θ s_i)/f(x_i) twice and use f″/f = g² − g′.
- Check the book treatment in Kassam 1988, ch. 7 ("Detection of random signals in additive noise", doi:10.1007/978-1-4612-3834-8_7). Ch. 6 covers narrow-band signals with random phase (envelope nonlinearities).
- *I derived this sketch myself; verify it against the book before writing.*

- **Corollary 1.1 (Gaussian ⇒ square law).** With f Gaussian, g(x) = x/σ² and g′ is constant, so T = xᵀRx/σ⁴ + const. Writing R = Σ_k λ_k v_k v_kᵀ gives T = Σ_k λ_k (v_k * x)² + const: a bank of band-pass square-law detectors.
  - This is exactly paper-1 Prop. 2 and the Volterra remark. **So EQC, the squared Hilbert envelope and the SES are the Gaussian-LO detector**, and paper 1's square law is optimal only for Gaussian noise.
- **Corollary 1.2 (architecture).** For general f, T = Σ_k λ_k (v_k * g(x))² − Σ R_ii g′(x_i), that is **score nonlinearity → band-pass bank → square law → sum**.
  - This is "LSL → EQC (w_r = w_g = v_k) → pooling". The diagonal term motivates an optional extra input channel g′(x).
  - For a cyclostationary R (fault period T_f), the quadratic form concentrates on the cyclic frequencies of the squared envelope of g(x), i.e. the SES of g(x) (Randall 2001; Antoni 2009). Formalise or cite.
- **Corollary 1.3 (classical laws as special cases).** "Score then square" maps the noise model to a front-end:

  | Noise model | g_f | Front-end |
  |---|---|---|
  | Laplace | sign(x)/b | sign → filter → square |
  | Cauchy | 2x/(γ² + x²) | bounded and redescending |
  | Student-t_ν | (ν+1)x/(νs² + x²) | — |
  | ε-contaminated Gaussian | Huber clip ψ_k (minimax-robust) | Huber-score then square |
  | Middleton Class A | closed-form series | — |
  | SαS | no closed form | approximations: Cauchy–Gaussian mixture, rational/polynomial fits, Li et al. 2018 ZMNL |

  - Separately, the **LO scale-change statistic** x·g_f(x) − 1 gives: Gaussian → x² (square law); Laplace → |x| (linear law); Student-t → (ν+1)x²/(νs² + x²) (saturated square law); Huber's minimax scale ψ = min(x², k²) − β (Huber 1964), the clipped square law of paper 1.
  - **These scale-change mappings are my own and need checking. Verify each before claiming it;** the Huber-scale mapping in particular must be checked in Huber & Ronchetti, *Robust Statistics*, ch. 5.
- **Theorem 2 (efficiency).** For T_g = Σ_{i≠j} R_ij g(x_i)g(x_j) with an odd g:
  - E_0[T_g] = 0.
  - Var_0 = 2Σ_{i≠j} R_ij² (E[g²])².
  - E_θ[T_g] ≈ θ² Σ_{i≠j} R_ij² (E[g′])².
  - Hence the efficacy is η(g) = (E[g′])²/E[g²] = (E[g g_f])²/E[g²], and ARE(g : g_f) = (η(g)/I(f))².
  - (a) **Square law:** E[x²] = ∞ for SαS with α < 2, so **ARE = 0 for every α < 2**.
  - (b) Any bounded g with E[g′] ≠ 0 has ARE > 0.
  - (c) **Gaussian cost of Huber k = 1.5:** η = 0.964, so ARE ≈ 0.93 (computed).
  - Produce a table or figure of ARE(α) for square, Huber(k), Cauchy, sign and the learned g, using `scipy.stats.levy_stable.pdf` and numerical derivatives.
  - *Verify the efficacy convention for second-order statistics; my scaling argument gives N ∝ 1/η².*
- **Proposition 3 (order matters / filter closure).** If n is i.i.d. SαS(α, γ), then n_w = w*n is SαS with the same α and scale γ‖w‖_α.
  - So paper-1's κ_w formula is undefined for α < 2, and filtering does not Gaussianise.
  - A post-filter robust clip acts on equally heavy-tailed samples and on a scale estimate inflated by impulse smearing. The pre-filter score acts where the i.i.d. LO theory holds.
  - Make this a rigorous comparison, e.g. efficacy of pre-filter Huber vs post-filter clip, or bounds plus Monte-Carlo.
- **Proposition 4 (boundedness).** If |g| ≤ M and |g′| ≤ M′, then |T| ≤ M²Σ|R_ij| + M′ tr R for any input.
  - Hence the outputs are finite and the variance is independent of the noise tails. This generalises the paper-1 corollary and explains H4.
  - LSL with b₂ > 0 is bounded by construction.
- **Caveats to discuss honestly:**
  - Real background is coloured, so the i.i.d. assumption needs pre-whitening (AR/LPC whitening, Sawalhi–Randall). Ablate learnable whitening.
  - Fault impulses are themselves impulsive. At high SNR a hard score can suppress them; identity initialisation and learnability address this, and clean accuracy must be checked.
  - The LO property is local (weak signal); at high SNR it is not optimal.

### 3.5 Pilot evidence (already run; detector level, no training)
`code/lod_prototype.py pilot --n 100` on the paper-1 simulator.
- Setup: 1797 rpm; 100 windows per class; fixed 15-tap band-pass filter at 2.4–4.2 kHz.
- Metric: mean AUC fault vs normal over outer/inner/ball, using the prominence at the class's fault frequency.
- Noise: G-SNR for α-stable noise, power SNR otherwise.
- Constants are untuned. One seed. **Preliminary only.**

| Noise, SNR | square (EQC) | clipped square (paper-1 RC, after BP) | log square | ReLU | **Huber(1.5) → BP → square** | Cauchy → BP → sq | sign → BP → sq |
|---|---|---|---|---|---|---|---|
| Gaussian 0 dB | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 0.921 | 0.934 |
| Gaussian −6 dB | 0.988 | 0.987 | 0.982 | 0.983 | 0.966 | 0.811 | 0.780 |
| Bernoulli–Gauss −6 dB | 0.721 | 1.000 | 0.998 | 0.977 | 1.000 | 0.932 | 0.961 |
| SαS α = 1.8, −6 dB G-SNR | 0.745 | 0.953 | 0.940 | 0.892 | 0.971 | 0.852 | 0.806 |
| SαS α = 1.5, −6 dB G-SNR | 0.533 | 0.784 | 0.742 | 0.642 | **0.967** | 0.865 | 0.790 |
| SαS α = 1.0, 0 dB G-SNR | 0.497 | 0.677 | 0.591 | 0.516 | **0.998** | 0.957 | 0.920 |
| SαS α = 1.0, −6 dB G-SNR | 0.499 | 0.477 | 0.473 | 0.474 | **0.953** | 0.902 | 0.789 |
| Class A (A = 0.1, Γ = 0.01) −6 dB | 0.917 | 0.991 | 0.990 | 0.981 | 1.000 | 0.904 | 0.948 |

**Reading.**
- Paper-1's post-filter clip works for finite-variance impulses but **fails for α ≤ 1.5**, as Prop. 3 predicts.
- A pre-filter score keeps AUC ≥ 0.95 at α = 1 and costs about 0.02 AUC under Gaussian noise at −6 dB, as Theorem 2(c) predicts.
- Badly scaled fixed scores (Cauchy, sign) cost a lot under Gaussian noise. This motivates a *learnable / calibrated* g.
- Re-run with more windows, several seeds and tuned constants before using any number in the paper. Raw rows are in `pilot_detector_auc.json`.

### 3.6 Method: the Learnable Score Layer (LSL)
The prototype class `LearnableScore` is in `code/lod_prototype.py` and passes its tests.
- **Input scaling:** u = x / s, with s = 1.4826·MAD_t(x) per window and channel (detached).
- **Form:** g(u) = u(a₀ + a₁u²)/(1 + b₁u² + b₂u⁴), with a₀ > 0 (exp) and b₁, b₂ ≥ 0 (softplus).
  - It is odd.
  - It is **identity at initialisation**, so the network starts exactly as the original square-law model.
  - It is **bounded when b₂ > 0** (degree 3 over degree 4).
  - It covers Gaussian, Cauchy/Student and Huber-like shapes.
  - Optionally it also outputs g′(u) for the diagonal LO term.
- **Alternatives to compare (choose by validation only):**
  - monotone or odd rational-quadratic splines;
  - a mixture of fixed families (linear, Huber, Cauchy) with softmax weights, which is more interpretable;
  - a small odd MLP (KAN-like; cite Liu et al., KAN, arXiv:2404.19756) as the "unstructured learnable activation" control.
- **Placement:**
  - **(a) front only:** after the input normalisation, before the EQC stem;
  - **(b) before every EQC** ("score-normalised quadratic convolution"), which targets nested-square-law overflow;
  - **(c) with a learnable whitening FIR** (identity initialisation, 31 taps) before the LSL.
- **Training modes:**
  - **M1 end-to-end** with cross-entropy.
  - **M2 noise-only calibration:** fit g on healthy or noise-only windows by score matching. Options: Hyvärinen 2005, JMLR 6:695–709; denoising score matching; or the local-Fisher-information objective of Zschetzsche et al. 2026. Then freeze g and train the rest. This is label-free and realistic, because healthy data is abundant.
  - **M3:** M2 initialisation followed by end-to-end fine-tuning.
- **Backbones:** `phyq_nomed`; its linear twin; the width-matched twin; WDCNN; ClassBD (front-end before its deconvolution); optionally DRSN-CW.
  - The same LSL is inserted in each, which shows the method is a module and not a PhyQ tweak.

### 3.7 Noise models and SNR protocol
Extend `phyq/data/noise.py::_unit_noise` with **new kinds only**; existing kinds stay byte-identical.
- `sas`: symmetric α-stable via Chambers–Mallows–Stuck (CMS), with α ∈ {2.0, 1.8, 1.5, 1.2, 1.0, 0.8}.
  - Parse the kind string, e.g. `sas1.5`.
  - Generate in float64 on the CPU generator, cast to float32 and check finiteness.
- `classa`: Middleton Class A, A ∈ {0.01, 0.1, 1}, Γ ∈ {0.001, 0.01, 0.1}.
- `student`: Student-t with ν ∈ {1.5, 3, 5}.
- Existing kinds: `impulsive` (Bernoulli–Gaussian), `impacts` (train only), `recorded` (NREL healthy gearbox, test only), `harmonic`, `pink`.
- **G-SNR convention** (Gonzalez, Paredes & Arce, IEEE TSP 54(10):3839–3851, 2006, doi:10.1109/TSP.2006.880306):
  - S₀ = exp(E log|n|), C_g = e^{γ_Euler} ≈ 1.781, G-SNR = P_s/(2C_g S₀²).
  - Normalise the noise to 2C_g S₀² = 1, which equals unit power for Gaussian noise. So **white-noise results are unchanged in expectation**.
  - Add a config key `eval.snr_convention: power|gsnr` (default `power`, the paper-1 behaviour).
  - Report α < 2 results only in G-SNR. For finite-variance families report both conventions.
- **Deterministic evaluation:** keep the paper-1 pattern `eval_generator(base_seed, snr, kind, batch_id)` (crc32 of the key) and fixed evaluation batch sizes, so every model sees the identical noisy test set and paired tests are valid.
- **Unseen-noise protocol:**
  - Train with `white` only (main), or with `white + impacts` (the IA setting of paper 1).
  - Test on all families.
  - **Never** train on the α-stable or Class-A families that are used for testing.
- Torch CMS snippet (port of the numpy version in the prototype):

```python
def _sas(shape, alpha, gen, device):
    V = (torch.rand(shape, generator=gen, dtype=torch.float64) - 0.5) * math.pi
    W = -torch.log(torch.rand(shape, generator=gen, dtype=torch.float64).clamp_min(1e-300))
    if abs(alpha - 1) < 1e-9:
        n = torch.tan(V)
    else:
        n = torch.sin(alpha * V) / torch.cos(V) ** (1 / alpha) * (torch.cos(V - alpha * V) / W) ** ((1 - alpha) / alpha)
    return n.clamp(-1e15, 1e15).float().to(device)
```

### 3.8 Experiments
**E0 — theory checks (CPU, no training).**
- Monte-Carlo verification of Theorem 1 (LO beats square law at matched size), Theorem 2 (ARE curves vs α) and Prop. 3 (pre- vs post-filter).
- Extend `scripts/sim_detector_laws.py` or the prototype. Use ≥ 500 windows per class and 3 noise seeds, with bootstrap CIs.

**E1 — simulator training.**
- Use `phyq/sim/bearing_sim.py` (4 classes, known fault frequencies) and `scripts/sim_mechanism.py` (training loop and prominence probes).
- Train PhyQ, PhyQ+LSL, linear twin and linear+LSL; 3 seeds.
- Test on the full noise grid. Also probe the prominence of the learned first layer at the true fault frequency.

**E2 — real data, main table.** The same 6 tasks and protocols as paper 1:
- CWRU `within_{0..3}HP`;
- IMS `chrono`;
- NREL `expwise`;
- SDUST `chrono`;
- PU `fold0..4` (2 seeds);
- PU `art2real`.

Use 3 seeds and `phyq_nomed` hyper-parameters (lr 2e-3, 80 epochs on non-PU tasks). **Do not re-tune per method.** Models:

| Group | Models |
|---|---|
| Reference | `phyq_nomed` (square law) |
| Proposed | `phyq_lsl_front`, `phyq_lsl_all` |
| Paper-1 baselines (re-run) | `phyq_rc`, `phyq_rc_imp` |
| Linear | linear twin, `noquad_lsl` |
| Other baselines | ClassBD, ClassBD+LSL, WDCNN, WDCNN+LSL, DRSN-CW |

Classical baselines:
- fast kurtogram + SES (Antoni 2007);
- log-cycligram band selection (Smith 2019);
- cyclic correntropy spectrum (Zhao 2019);
- optimised SK under EMI (Smith 2016).

**E3 — unseen-noise generalisation matrix.** Rows are training noise (white; white + impacts). Columns are test families × SNR. Show the full curves for α.

**E4 — label-free calibration (M2/M3).** Calibrate g on healthy training windows only. Compare M1 vs M2 vs M3. Show the learned g against the theoretical g_f for the noise fitted on those windows (α-stable fit by `levy_stable.fit` or a quantile method).

**E5 — ablations.**
- Placement (front / all / whitening).
- Parameterisation (rational / spline / mixture / MLP).
- With vs without the g′ channel.
- MAD scale vs a learned scale.
- Bounded (b₂ > 0) vs unbounded.

**E6 — interpretability.**
- Learned g curves per dataset.
- SES of g(x) vs SES of x.
- Stem-output fault-frequency prominence (reuse `scripts/interpret.py` and `scripts/interp_fault_types.py`).

**E7 — cost.** Parameters, MACs and latency at batch size 1 (`scripts/profile_models.py`, `thop`). State the device precisely: paper-1 latencies were measured on the GTX 1650 GPU at batch size 1.

**Statistics (as in paper 1):**
- Wilcoxon signed-rank over (task, seed) pairs; Holm correction within *pre-declared* families.
- Window-level paired bootstrap 95% CIs.
- McNemar on pooled windows where appropriate.
- The minimum Wilcoxon p at n = 3 is 0.25. Never claim significance from 3 seeds of a single task.
- Use `scipy.stats.binomtest`; statsmodels is unavailable in the sandbox.
- Accuracy: real data is stored in %, simulator accuracy as a fraction. Round half up.
- Report the non-finite share for every quad model under heavy-tailed noise. NLL is undefined when outputs are non-finite.

**Compute budget.** One GTX 1650. Estimate first with `scripts/estimate_time.py`.
- **Set `save_checkpoint: true`** for all paper-2 runs. Paper-1 runs saved no checkpoints, so adding a test noise later required retraining.
- Then new test families can be evaluated without retraining. Write an `eval_only` script that loads checkpoints and evaluates new noise kinds.
- Order the runs: SDUST and CWRU first, then the rest.

### 3.9 Deliverables and timeline (about 16 weeks)
| Weeks | Work |
|---|---|
| 1–2 | Theory write-up (Theorems 1–2, Props 3–4) with verified proofs; E0; `PREREG.md` |
| 3–4 | Implement noise kinds, G-SNR, LSL, configs and unit tests (keep the 105 old tests green); smoke runs |
| 5–9 | E1–E3 runs on the user's GPU (resumable suites); E4–E5 |
| 10–11 | Analysis, figures, `NUMBER_PROVENANCE.md` for paper 2 |
| 12–15 | Writing (MSSP format) |
| 16 | Internal review |

**Target journal:** MSSP. Alternatives: IEEE TIM, IEEE TII, Measurement, JSV. MSSP limits: abstract ≤ 250 words, 1–7 keywords, 3–5 highlights of ≤ 85 characters.

---

## 4. Codebase map (root of `bearing-lod`, identical to `PhyQ-Bearing/` of paper 1; package version `phyq/__init__.py` = "10.10" → bump to "2.0" when the first paper-2 change lands)

**Model and layer code:**
- `phyq/models/phyq_paper.py`:
  - `QuadraticConv1d` (EQC, optional `clip`); `robust_clip`; `_conv(quad, …)`.
  - `PhyQTransNet` with config keys `quad`, `attention`, `shrink`, `transformer`, `stats`, `fusion`, `act`, `input_norm` (instance|robust|none), `eqc_clip`, `eqc_clip_layers` (all|front), `width_mult`, `prefilter`.
  - The forward pass is: prefilter → input norm → stem → 3 branches (mean) → fusion_conv → deep_stage → width_proj → Transformer → gated fusion with `stat_features_11` → classifier.
  - **Add LSL here** behind keys such as `model.score: {enabled: false, placement: front|all, form: rational|mixture|spline|mlp, whiten: false, deriv_channel: false}`, defaulting to off.
- `phyq/models/baselines.py`: WDCNN, QCNN, DRSN, ClassBD (`physics_loss=false` always), CNNTransformer, StatsMLP.
- `phyq/models/layers.py`: legacy layers (QuadConv1d, MetaACON, SE, SoftShrink, EnvelopeSpectrum, MED).
- `phyq/models/__init__.py`: `REGISTRY`, `build_model`. Put the new module in, for example, `phyq/models/score.py`.

**Data code:**
- `phyq/data/noise.py`: `add_noise(x, snr_db, kind, mode, ref_power, gen)`, `_unit_noise`, `eval_generator`, `TrainNoiseAugment`. SNR modes are relative / absolute / mixed.
- `phyq/data/noise_bank.py`: the recorded NREL noise.
- `phyq/data/{splits,windows,pipeline,recording,torch_dataset}.py`: leakage-safe splits (`assert_no_leakage`), windows and caching.
- `phyq/data/datasets/*.py`: loaders.

**Simulator, engine and runners:**
- `phyq/sim/bearing_sim.py`: simulator (McFadden–Smith / Randall–Antoni model; SKF 6205 geometry; 12 kHz; 2048 samples), `add_white`, `add_impulsive`.
- `phyq/engine/{trainer,evaluate,metrics}.py`; `phyq/runner.py`; `phyq/suite.py`.
- `phyq/analysis/stats_tests.py` (Wilcoxon / McNemar / bootstrap); `phyq/analysis/tables.py`.
- `configs/base.yaml`: global defaults.
  - Window 2048, batch 64, lr 2e-3, OneCycle, label smoothing 0.05.
  - `noise_aug` white, p = 0.8, SNR U[−10, 10], mode mixed.
  - Selection on validation macro-F1 over {clean, 0, −6} with noise seed 777; evaluation noise seed 12345.
  - Evaluation SNRs −10…10.
- `configs/models/*.yaml`; `configs/datasets/*.yaml` (split variants); `configs/experiments/*.yaml`.
  - Copy the pattern of `phyq_nomed_tuned.yaml`, `capacity_twin_main.yaml` and `robust_full.yaml`.

**Scripts:**
- `run_suite.py <suite.yaml> [overrides] --datasets … --models … --seeds … --dry`. Overrides go **before** `--datasets`. It skips finished runs and runs each experiment in a child process.
- `run.py`, `make_tables.py`, `sim_detector_laws.py`, `sim_mechanism.py`, `sim_saturation.py`, `interpret.py`, `profile_models.py`, `estimate_time.py`, `pro_figures.py` (paper-1 figure style: Arial 7 pt; fonts via `PHYQ_FONT_DIR`), `paper_assets.py`.
- `nll_table.py` and `docs/NUMBER_PROVENANCE.md` show the provenance discipline to copy.

**Tests:** `python -m pytest -q tests --basetemp=<tmp> -p no:cacheprovider` (105 tests; mock data in `tests/mock_data.py`).

**Known pitfalls:**
- YAML `1e-3` loads as a string; write `0.001`.
- Any silent child crash is labelled "CUDA fault". Diagnose with `python -X faulthandler scripts/run.py … --no-isolate`.
- float16 AMP overflows in EQC, so PhyQ trains in fp32 (`train.amp: false`). Keep LSL models in fp32 too.
- NREL loader: a pyarrow string-index bug was fixed in v10.10b. It was **not** a GPU problem.
- PU uses batch size 32, 8192-sample windows and evaluation batch size 64. Keep the evaluation batch size fixed, because noise realisations are tied to batches.

---

## 5. Key references (DOIs; ★ = verify the details before citing)

**Detection theory and non-Gaussian noise:**
- Kassam, S.A. (1988) *Signal Detection in Non-Gaussian Noise*, Springer. doi:10.1007/978-1-4612-3834-8; ch. 7 doi:10.1007/978-1-4612-3834-8_7, ch. 6 doi:10.1007/978-1-4612-3834-8_6.
- Middleton, D. (1977) Statistical-physical models of electromagnetic interference, IEEE Trans. EMC 19(3):106–127. doi:10.1109/TEMC.1977.303527.
- ★ Spaulding & Middleton (1977) Optimum reception in an impulsive interference environment, Part I, IEEE Trans. Commun. 25(9):910–923.
- Shao, M., Nikias, C.L. (1993) Signal processing with fractional lower order moments: stable processes and their applications, Proc. IEEE 81(7):986–1010. doi:10.1109/5.231338.
- ★ Nikias & Shao (1995) *Signal Processing with Alpha-Stable Distributions and Applications*, Wiley.
- ★ Chambers, Mallows & Stuck (1976) A method for simulating stable random variables, JASA 71(354):340–344.
- Gonzalez, Paredes & Arce (2006) Zero-order statistics, IEEE TSP 54(10):3839–3851. doi:10.1109/TSP.2006.880306 (G-SNR).
- ★ Huber, P.J. (1964) Robust estimation of a location parameter, Ann. Math. Statist. 35(1):73–101. Also Huber & Ronchetti (2009) *Robust Statistics*, 2nd ed., Wiley.
- ★ Kassam & Poor (1985) Robust techniques for signal processing: a survey, Proc. IEEE 73(3):433–481.
- Li et al. (2018) Locally optimal detector design in impulsive noise with unknown distribution, EURASIP J. Adv. Signal Process. doi:10.1186/s13634-018-0560-x.
- Zschetzsche et al. (2026) Detection of weak signals under arbitrary noise distributions, arXiv:2603.01737, code https://github.com/jonaslindenberger/LRao-detector. **Closest ML-for-LO work; differentiate.**
- ★ Hyvärinen, A. (2005) Estimation of non-normalized statistical models by score matching, JMLR 6:695–709.

**Bearing diagnostics under non-Gaussian noise:**
- Borghesani, P., Antoni, J. (2017) CS2 analysis in presence of non-Gaussian background noise — effect on traditional estimators and resilience of log-envelope indicators, MSSP 90. doi:10.1016/j.ymssp.2016.12.033.
- Antoni & Borghesani (2019) A statistical methodology for the design of condition indicators, MSSP. doi:10.1016/j.ymssp.2018.05.012.
- Smith, Borghesani, Ni, Wang, Peng (2019) Optimal demodulation-band selection … (log-cycligram), MSSP 134:106303. doi:10.1016/j.ymssp.2019.106303.
- Smith et al. (2016) Optimised spectral kurtosis … under electromagnetic interference, MSSP. doi:10.1016/j.ymssp.2015.12.034.
- Chen et al. (2025) Generalized envelopes, MSSP 224:112026. doi:10.1016/j.ymssp.2024.112026.
- Zhao, Qin, He, Jia, Kou (2019) Cyclic correntropy spectrum under impulsive noise, Entropy 21(1):50. doi:10.3390/e21010050.
- Ni et al. (2021) correntropy-based band selection under impulsive and cyclostationary interference, MSSP 153:107498. doi:10.1016/j.ymssp.2020.107498.
- Hebda-Sobkowicz, Zimroz, Pitera, Wyłomańska (2020) conditional variance band selector, MSSP 145:106971. doi:10.1016/j.ymssp.2020.106971.
- Hebda-Sobkowicz, Zimroz, Wyłomańska (2020) comparison of IFB selectors in non-Gaussian noise, Appl. Sci. 10(8):2657. doi:10.3390/app10082657.
- Kruczek, Zimroz, Wyłomańska (2020) How to detect cyclostationarity in heavy-tailed signals, Signal Process. 172:107514. doi:10.1016/j.sigpro.2020.107514.

**Classical envelope analysis:**
- Randall & Antoni (2011) Rolling element bearing diagnostics — a tutorial, MSSP 25(2):485–520.
- ★ Randall, Antoni, Chobsaard (2001) Relationship between spectral correlation and envelope analysis, MSSP 15(5):945–962. doi:10.1006/mssp.2001.1415.
- ★ Antoni (2007) Fast computation of the kurtogram, MSSP 21(1):108–124.
- ★ Sawalhi, Randall, Endo (2007) MED + SK, MSSP 21(6):2616–2633 (AR whitening).

**Deep learning:**
- Borghesani et al. (2023) A Fourier-based explanation of 1D-CNNs, MSSP. doi:10.1016/j.ymssp.2023.110865.
- Liao et al. (2025) ClassBD, MSSP. doi:10.1016/j.ymssp.2024.111750.
- Liao et al. (2023) Qttention QCNN, IEEE TIM. doi:10.1109/tim.2023.3259031.
- Zhao et al. (2020) DRSN, IEEE TII. doi:10.1109/tii.2019.2943898.
- ★ Zhang et al. (2017) WDCNN, Sensors 17(2):425.
- Fan et al. (2020) Universal approximation with quadratic deep networks, Neural Netw. doi:10.1016/j.neunet.2020.01.007.
- Vieira et al. (2026) realistic evaluation (bearing-level splits), MSSP 258:114640. doi:10.1016/j.ymssp.2026.114640.
- Wu et al. (Oct 2026) LBEF-WDCNN, *Machines* (learnable band-selective envelope; DRSN-CW stronger under severe impulse noise). ★ Volume and pages to be fetched.
- ★ Liu et al. (2024) KAN, arXiv:2404.19756.

**Datasets:** Lessmeier 2016 (PU); Smith & Randall 2015, MSSP, doi:10.1016/j.ymssp.2015.04.021 (CWRU benchmark); Qiu 2006 (IMS); Sheng 2012, doi:10.2172/1048981 (NREL); SDUST GitHub.

**Do not cite** (rejected in paper 1): Abburi; Eren RSI 2019.

---

## 6. Your first session checklist
1. Read from `bearing-lod`: `README.md`, `phyq/models/phyq_paper.py`, `phyq/data/noise.py`, `scripts/sim_detector_laws.py`, `configs/base.yaml` and `configs/experiments/robust_full.yaml` from GitHub.
2. Re-derive and **verify** Theorem 1, Theorem 2 and Prop. 3 in writing. Mark anything you cannot prove as a conjecture.
3. Run `code/lod_prototype.py selftest` and `pilot --n 300` with 3 seeds. Then write `docs/paper2/PREREG.md` with the hypotheses, families, metrics and the stopping rule.
4. Implement the noise kinds, G-SNR, LSL, configs and tests as **opt-in** changes. Prove backward compatibility with a test showing that `score.enabled=false` gives bitwise-identical outputs and that the old noise kinds are unchanged.
5. Give the user (in Persian) a patch zip and a single PowerShell one-liner to apply it, test it, commit and push. Then give a one-liner that starts a smoke suite.
6. Keep a `docs/paper2/NOTES_FA.md` changelog for the user and an English `docs/paper2/NUMBER_PROVENANCE.md`.
