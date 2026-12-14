## Equations / algorithm

**Data loading**
- Load `data.csv` with columns: `t, x, y, z, dx, dy, dz` (derivatives are numerical and noisy).
- Let `m` be the number of rows (time samples).
- Form state matrix `X ∈ ℝ^{m×3}` = `[x, y, z]` and derivative matrix `Ẋ ∈ ℝ^{m×3}` = `[dx, dy, dz]`.

**Library construction Θ(X)**
- Construct a library matrix `Θ ∈ ℝ^{m×p}` containing all polynomial monomials in `(x, y, z)` up to total degree 5 (i.e., all `x^i y^j z^k` with `i+j+k ≤ 5`, including the constant term `i=j=k=0`).
- Order of columns is arbitrary but must be fixed and recorded; the column corresponding to `x^1 y^0 z^1` (i.e., `x*z`) must be identifiable.
- Let `p` be the number of library terms.

**Column normalization**
- Normalize each column of `Θ` to unit ℓ2-norm: `Θ_norm[:,j] = Θ[:,j] / ||Θ[:,j]||_2` for `j=1..p`.
- Store the norms `scale_j = ||Θ[:,j]||_2` to rescale coefficients later.

**Sparse regression (Sequential Thresholded Least-Squares — STLSQ)**
For each of the three equations `k ∈ {0,1,2}` corresponding to `dx/dt, dy/dt, dz/dt`:
1. Initialize coefficient vector `ξ_k ∈ ℝ^p` by ordinary least squares: `ξ_k = argmin ||Ẋ[:,k] - Θ_norm ξ||_2^2`.
2. Set threshold `λ = 0.1` (see Gaps).
3. Repeat until convergence (no coefficient changes magnitude below `λ` in an iteration) or `max_iter = 20`:
   a. Identify small coefficients: `small = {j : |ξ_k[j]| < λ}`.
   b. Set `ξ_k[small] = 0`.
   c. Re-solve least squares on the remaining (non-zero) support: `ξ_k[support] = argmin ||Ẋ[:,k] - Θ_norm[:,support] ξ||_2^2`.
4. After convergence, rescale coefficients to original library scaling: `Ξ_k[j] = ξ_k[j] / scale_j` for `j=1..p`.
5. Store `Ξ_k` as column `k` of `Ξ ∈ ℝ^{p×3}`.

**Target extraction**
- Identify the column index `j_xz` in `Θ` corresponding to the monomial `x*z` (i.e., `x^1 y^0 z^1`).
- The recovered coefficient for `xz` in the `dy/dt` equation is `Ξ[j_xz, 1]` (0-based indexing: row `j_xz`, column 1).
- This scalar is the `candidate_result`.

## Build order

1. **Load data** — Read `data.csv`; verify columns `t,x,y,z,dx,dy,dz`; extract `X` and `Ẋ`.
2. **Build library Θ** — Generate all monomials `x^i y^j z^k` with `i+j+k ≤ 5`; record column order; find index `j_xz` for `x*z`.
3. **Normalize Θ** — Compute column norms `scale_j`; produce `Θ_norm`.
4. **STLSQ for each equation** — For `k=0,1,2`, run the iterative thresholded least-squares algorithm to obtain `Ξ_k`; assemble `Ξ`.
5. **Extract target coefficient** — Read `Ξ[j_xz, 1]`; this is the coefficient of `xz` in the recovered `dy/dt` equation.
6. **Write candidate_result** — Output the single scalar `Ξ[j_xz, 1]` as `candidate_result`.

## Assumptions

- Polynomial library includes all monomials up to total degree 5 (not just pure powers).
- Column normalization of Θ is applied before regression and coefficients are rescaled afterward.
- Sparse regression uses Sequential Thresholded Least-Squares (STLSQ) with threshold λ=0.1 and max 20 iterations.
- No additional denoising/filtering of the provided `dx,dy,dz` is performed; they are used as-is.
- The `xz` term corresponds exactly to the monomial `x^1 y^0 z^1` in the library.
- The dy/dt equation is the second column of Ẋ (index 1).
- Convergence of STLSQ is determined by support stability (no new coefficients thresholded) within max_iter.

---

**Gaps and recorded assumptions**

1. **Polynomial library composition** — Paper states "polynomials Θ(X) in (x, y, z) up to fifth order" but does not explicitly list whether all cross-terms up to total degree 5 are included or only a subset. Assumption: include all monomials `x^i y^j z^k` with `i+j+k ≤ 5`. This is standard for SINDy polynomial libraries and matches the dimension needed to capture the Lorenz equations (which are quadratic).

2. **Sparse regression algorithm and threshold** — Paper mentions both LASSO and "sequential thresholded least-squares" (Code 1 in SI Appendix) but does not give the threshold value, max iterations, or convergence criterion for the Lorenz example. Assumption: STLSQ with λ=0.1, max_iter=20, convergence when support stops changing. λ=0.1 is a common default in SINDy implementations; the 0.03% accuracy claim suggests the true terms are well above this threshold.

3. **Column normalization** — Paper says "it may be helpful to normalize the columns of Θ(X), especially when entries of X are small" but does not state whether it was done for the Lorenz example. Assumption: normalize columns to unit ℓ2-norm before regression and rescale coefficients after. This is standard practice to make the threshold λ meaningful across terms of different magnitudes.

4. **Derivative handling** — The harness provides `dx,dy,dz` as numerical (noisy) derivatives. Paper describes total variation regularization for denoising when only state data are available, but does not specify whether to apply it when derivatives are already given. Assumption: use provided derivatives directly without additional filtering, as the harness supplies them in the same format as the paper's noisy derivative case.

5. **Data sampling (time span, dt, m)** — Paper gives initial condition and parameters but not the integration time span, time step, or number of samples for the specific noisy-data run. Assumption: the harness's `data.csv` contains a representative trajectory of sufficient length (m ≫ p) for the regression to be well-posed; no subsampling or truncation is applied.

6. **Term identification / indexing** — Paper does not specify the column ordering of Θ. Assumption: any fixed ordering is acceptable as long as the `x*z` column is correctly identified; the final extraction uses the monomial identity, not a fixed index.

7. **Convergence criterion for STLSQ** — Paper does not define convergence. Assumption: iterate until the set of non-zero coefficients (support) stops changing or max_iter=20 is reached. This is the standard STLSQ stopping rule.

8. **Noise level in provided derivatives** — Paper reports 0.03% coefficient accuracy for the noisy Lorenz example but does not state the noise magnitude used. Assumption: the harness's `data.csv` uses a noise level comparable to the paper's noisy example; the STLSQ threshold λ=0.1 is robust to that noise level given the reported accuracy.