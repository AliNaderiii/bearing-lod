# Written verification of Theorem 1, Theorem 2, and Proposition 3

**Status:** Initial derivation; unresolved conditions and corrections are explicit. This is not yet a validated proof against Kassam (1988).

## Theorem 1 — locally optimal statistic for a weak random signal

Let `x_i = θ s_i + n_i`, where the noise samples are independent with common density `f`, the random vector `s` is independent of the noise, `E[s]=0`, and `E[ssᵀ]=R`. Under `H0`, the likelihood ratio is

`Λ_θ(x) = E_s [∏_i f(x_i - θ s_i)/f(x_i)]`.

Assume differentiation under the expectation/integral is justified, `f` is twice differentiable, and the resulting expressions are integrable. At `θ=0`, `Λ_0=1`. Differentiating once gives

`Λ′_0(x) = -∑_i E[s_i] f′(x_i)/f(x_i) = 0`.

Differentiating twice, terms with `i≠j` contribute `E[s_i s_j] f′(x_i)f′(x_j)/(f(x_i)f(x_j))`; diagonal terms contribute `E[s_i²] f″(x_i)/f(x_i)`. Define `g_f=-f′/f`. The two minus signs in the cross-product cancel, so

`Λ″_0(x) = ∑_{i≠j} R_ij g_f(x_i)g_f(x_j) + ∑_i R_ii f″(x_i)/f(x_i)`.

Since `g_f′ = -f″/f + (f′/f)² = -f″/f + g_f²`, we have `f″/f = g_f²-g_f′`. Therefore

`Λ″_0(x) = g_f(x)ᵀ R g_f(x) - ∑_i R_ii g_f′(x_i)`.

This verifies the displayed identity and sign, provided the stated differentiation/regularity conditions hold. A locally optimal test uses this second derivative (or its centered version); the exact threshold and treatment of one-sided `θ→0⁺` depend on the testing convention.

**Gaussian corollary.** For `f=N(0,σ²)`, `g_f(x)=x/σ²` and `g_f′=1/σ²`; thus `T=xᵀRx/σ⁴-tr(R)/σ²`. If `R=∑_k λ_k v_kv_kᵀ`, the data-dependent term is `∑_k λ_k(v_kᵀx)²/σ⁴`, i.e. a weighted square-law bank. The constant term does not affect ranking at fixed `R`. The interpretation of `v_k` as convolutional band-pass filters requires the additional stationarity/circulant or Fourier-diagonalization assumptions; it does not follow for arbitrary covariance `R`.

**Conjecture / unverified extension:** For cyclostationary bearing signals, the covariance eigenstructure and resulting quadratic statistic can be linked to cyclic frequencies of the squared envelope of `g(x)`. This requires a precise cyclostationary model and citation/derivation; not established by the finite-dimensional identity alone.

## Theorem 2 — efficacy and the square-law under SαS noise

Let `Y_i=g(X_i)` under `H0`, with independent symmetric `X_i`, odd `g`, `E[Y_i]=0`, and `μ₂=E[g(X)^2]<∞`. Define the off-diagonal statistic

`T_g = ∑_{i≠j} R_ij Y_iY_j`.

Then `E_0[T_g]=0`. For ordered-pair summation, independence and zero means imply that only identical or reversed index pairs contribute to the variance. Consequently

`Var_0(T_g) = ∑_{i≠j} R_ij (R_ij+R_ji) μ₂² = 2∑_{i≠j} R_ij² μ₂²`, using symmetric R and ordered summation. Equivalently this is `4∑_{i<j}R_ij² μ₂²`. The factor 2 in the stated ordered-sum formula is therefore correct.

For possibly nondifferentiable g (including Huber, clipping, and sign), write `m(a)=E[g(a s+X)|s]=∫g(x)f(x-a s)dx`. Under differentiability of f and domination permitting differentiation under the integral, `m′(0)=s∫g(x)(-f′(x))dx=s E[g(X)g_f(X)]`. Thus no derivative of g is required. For small `θ`, the off-diagonal expectation is

`E_θ[T_g] = θ² (E[g g_f])² ∑_{i≠j} R_ij² + o(θ²)`. This assumes the local-mean expansion is uniform enough to exchange expectation over s and the finite sum.

Thus the leading mean divided by standard deviation is proportional to

`η(g) = (E[g g_f])²/E[g²]`.

For differentiable g, integration by parts yields `E[g′(X)]=E[g(X)g_f(X)]` when boundary terms vanish; for nondifferentiable bounded g use the score integral directly. Cauchy–Schwarz gives `η(g)≤I(f)`, with equality when g is proportional to `g_f`. Define `η(g)=(E[g g_f])²/E[g²]`. The deflection (mean shift divided by standard deviation) is `d=θ² sqrt(∑_{i≠j}R_ij²/2) η(g)` under this ordered-sum convention. Since `∑R_ij²∝N`, equal deflection requires `N∝1/η²`; hence `ARE(g1:g2)=(η1/η2)²`, explicitly a sample-size ratio for equal deflection. If Kassam defines efficacy as η², the conventions agree. Pitman ARE additionally requires asymptotic normality; it must not be invoked for the square-law statistic under α<2.

For SαS with `α<2`, replace the zero-ARE assertion with explicit rate/inconsistency claims. (i) For energy `ΣX_i²`, `X_i²` has tail index α/2<1, so its noise sum is order `N^(2/α)`; the signal-energy term is order `Nθ²` and the cross-term is order `N^(1/α)`. Since `2/α>1`, fixed θ cannot separate the hypotheses asymptotically: the energy detector is inconsistent. (ii) For adjacent off-diagonal square products, products have tail index α (possibly with logarithmic factors); noise is order about `N^(1/α)` while mean signal is order `Nθ²`. This suggests consistency only for α>1, with deflection order `N^(1-1/α)`, slower than √N, and inconsistency for α≤1. These product-sum rate claims require a formal dependence/tail theorem and remain **conjectures pending proof**. (iii) For bounded g with nonzero `E[g g_f]`, finite variance and a suitable CLT yield √N separation. Therefore zero Pitman ARE comparison to bounded scores is not justified for the non-normal square-law case; use inconsistency/rate comparisons instead.

If `g` is bounded and `E[g²]>0`, the denominator is finite; if additionally `E[g g_f]` exists and is nonzero, this efficacy is finite and strictly positive. Boundedness alone does not imply positive efficiency.

**Unverified number:** Huber `k=1.5` under standard Gaussian noise has `η≈0.964` and squared equal-deflection ARE approximately `0.93`; reproduce numerically before quoting.

## Proposition 3 — closure of symmetric α-stable distributions under linear filtering

Let `n_k` be independent SαS random variables with characteristic functions `φ_k(t)=exp(-γ^α|t|^α)` (this fixes the scale convention). For a finite deterministic filter `w=(w_k)`, `y=∑_k w_k n_k` has characteristic function

`φ_y(t)=∏_k φ_k(w_k t)=exp[-γ^α |t|^α ∑_k |w_k|^α]`.

This is SαS with the same stability parameter `α` and scale `γ_y=γ(∑|w_k|^α)^(1/α)=γ||w||_α`. Thus finite linear filtering preserves the tail index; it does not turn an SαS process into a finite-variance/Gaussian process. For nonzero scale and `α<2`, the filtered marginal still has infinite second moment, so the finite-fourth-moment kurtosis expression used for paper-1 finite-variance impulsive noise is inapplicable.

Conditions: independent identically distributed SαS innovations, deterministic finite filter, and the specified SαS parameterization. For infinite filters, convergence conditions must be stated (typically `∑|w_k|^α<∞`). Correlated stable inputs or a non-SαS stable process require a separate argument.

**Not proved by closure:** that post-filter clipping performs worse than pre-filter score transformation, that a scale estimator is necessarily inflated by impulse smearing, or any end-to-end diagnostic performance ordering. These are empirical hypotheses (H2) or require separate efficacy/bounds. Filtering changes the scale, but a consistently scale-normalized clip might compensate; therefore no universal superiority claim is warranted from this proposition alone.
