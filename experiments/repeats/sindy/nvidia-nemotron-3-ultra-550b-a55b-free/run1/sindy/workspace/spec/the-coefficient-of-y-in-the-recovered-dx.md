## Equations / algorithm

**1. Load data**
Read `data.csv` with columns `t, x, y, z, dx, dy, dz`. Let `m` be the number of rows. Form the state matrix `X ∈ ℝ^{m×3}` where each row is `[x(t_i), y(t_i), z(t_i)]` and the derivative matrix `Ẋ ∈ ℝ^{m×3}` where each row is `[dx(t_i), dy(t_i), dz(t_i)]`.

**2. Normalize columns of X (optional, see Assumptions)**
If normalizing: compute column means `μ_X ∈ ℝ^3` and standard deviations `σ_X ∈ ℝ^3` (using sample std, ddof=1). Define `X_norm = (X - μ_X) / σ_X` (broadcast over rows). Also normalize `Ẋ` by `σ_X` (derivatives scale same as state): `Ẋ_norm = Ẋ / σ_X`. If not normalizing, `X_norm = X`, `Ẋ_norm = Ẋ`.

**3. Build polynomial library Θ(X_norm) up to 5th order**
Construct the library matrix `Θ ∈ ℝ^{m×p}` where each column is a candidate function. The library consists of all monomials in `(x, y, z)` of total degree 0 through 5:
- Degree 0: `1` (constant column of ones)
- Degree 1: `x, y, z`
- Degree 2: `x², xy, xz, y², yz, z²`
- Degree 3: all 10 monomials of total degree 3
- Degree 4: all 15 monomials of total degree 4
- Degree 5: all 21 monomials of total degree 5
Total `p = 56` columns. Order of columns is fixed: ascending total degree, and within each degree, lexicographic order in `(x, y, z)` with `x > y > z` (i.e., `x^a y^b z^c` sorted by `(a+b+c, a, b, c)` descending).

**4. Normalize columns of Θ (see Assumptions)**
If normalizing: compute column norms `norm_Θ_j = ||Θ[:,j]||_2` for each column `j`. Define `Θ_norm = Θ / norm_Θ` (broadcast over rows). Store `norm_Θ` for later coefficient rescaling. If not normalizing, `Θ_norm = Θ`, `norm_Θ = ones(p)`.

**5. Sequential thresholded least-squares (STLSQ) for each row of Ẋ**
For each target derivative `k ∈ {0,1,2}` corresponding to `dx/dt, dy/dt, dz/dt`:
- Let `b = Ẋ_norm[:, k]` (or `Ẋ[:, k]` if not normalized).
- Initialize `ξ = (Θ_norm^T Θ_norm)^{-1} Θ_norm^T b` (ordinary least squares).
- Repeat until convergence (max 20 iterations):
  a. Identify small coefficients: `small = |ξ| < threshold`.
  b. Set `ξ[small] = 0`.
  c. Regress on remaining support: `ξ[~small] = (Θ_norm[:, ~small]^T Θ_norm[:, ~small])^{-1} Θ_norm[:, ~small]^T b`.
  d. If support unchanged from previous iteration, break.
- After convergence, rescale coefficients if library was normalized: `ξ_final = ξ / norm_Θ` (element-wise division). If not normalized, `ξ_final = ξ`.
- Store `ξ_final` as column `k` of `Ξ ∈ ℝ^{p×3}`.

**6. Extract target coefficient**
The recovered `dx/dt` equation corresponds to the first column of `Ξ` (index 0). The coefficient of `y` is the entry in `Ξ` at the row corresponding to the library term `y` (degree-1 monomial `y`). Per the column ordering in step 3, the `y` term is at index 2 (0: constant, 1: x, 2: y, 3: z, ...). The target scalar is `Ξ[2, 0]`.

## Build order

1. **Load and parse data.csv** → produces `X (m×3)`, `Ẋ (m×3)`, `t (m,)`.
   - *Depends on*: nothing (first step).
   - *Breaks if skipped*: all subsequent steps need the data matrices.

2. **Compute normalization statistics for X and Ẋ** (if normalizing) → produces `μ_X (3,)`, `σ_X (3,)`, `X_norm (m×3)`, `Ẋ_norm (m×3)`.
   - *Depends on*: step 1.
   - *Breaks if skipped*: library construction uses `X_norm`; derivative scaling must match.

3. **Build polynomial library Θ(X_norm) up to 5th order** → produces `Θ (m×56)`, `term_names (list of 56 strings)`.
   - *Depends on*: step 2 (needs `X_norm`).
   - *Breaks if skipped*: regression needs the library matrix.

4. **Compute column norms of Θ and normalize** (if normalizing) → produces `Θ_norm (m×56)`, `norm_Θ (56,)`.
   - *Depends on*: step 3.
   - *Breaks if skipped*: STLSQ operates on `Θ_norm`; coefficients must be rescaled by `norm_Θ`.

5. **Run STLSQ for each of the 3 derivative components** → produces `Ξ (56×3)`.
   - *Depends on*: steps 2, 4 (needs `Θ_norm`, `Ẋ_norm`, `norm_Θ`).
   - *Breaks if skipped*: no sparse coefficient matrix to extract from.

6. **Extract the coefficient of y in the dx/dt equation** → produces scalar `candidate_result = Ξ[idx_y, 0]` where `idx_y` is the row index of the `y` term in `term_names` (expected index 2).
   - *Depends on*: step 5 (needs `Ξ` and `term_names` from step 3).
   - *This is the final scalar written as `candidate_result`.*

## Assumptions

- The paper states "polynomials Θ(X) in (x, y, z) up to fifth order" but does not explicitly list whether the constant (degree-0) term is included. The schematic in Fig. 1 and Eq. 2 show Θ(X) = [1 | X | X^P2 | X^P3 | ...], implying a constant column. We assume the constant term is included.
- The paper mentions two sparse regression approaches: LASSO and sequential thresholded least-squares (STLSQ, Code 1 in SI Appendix). The main text does not specify which was used for the Lorenz example. We assume STLSQ as it is the named "SINDy algorithm" in the SI Appendix and is computationally appropriate for this problem size.
- The STLSQ threshold value is not given in the main text (Code 1 is in SI Appendix). We assume a threshold of 0.05 (a common default in later SINDy implementations) but this is a critical hyperparameter.
- The paper says "it may be helpful to normalize the columns of Θ(X), especially when entries of X are small" but does not state whether normalization was applied to the Lorenz example. We assume column normalization of Θ is performed, and state derivatives are scaled consistently with state normalization.
- The paper describes using total variation regularization to denoise derivatives when only state data are available. The harness supplies `dx, dy, dz` columns directly; we assume no additional derivative filtering is applied.
- The column ordering within each polynomial degree is not specified. We assume lexicographic order with `x > y > z` (i.e., powers of `x` vary fastest), which is standard for multivariate polynomial libraries.
- The maximum number of STLSQ iterations is not specified. We assume 20 iterations as a safe upper bound for convergence on a 56-term library.
- The paper reports coefficients accurate to within 0.03% but does not specify the noise level, integration time span, sampling rate, or initial condition used for the specific run that produced that accuracy (only the canonical parameters σ=10, β=8/3, ρ=28 and initial condition (-8,7,27) are given). The harness supplies a fresh `data.csv` with undisclosed system constants; we assume the same library and regression procedure will recover the coefficient of `y` in `dx/dt` to within the stated tolerance.

## Gaps

1. **STLSQ threshold value**
   - *Question*: What threshold value was used in the sequential thresholded least-squares regression for the Lorenz example?
   - *Assumption made*: threshold = 0.05 (a commonly used default in subsequent SINDy literature and the PySINDy package).
   - *How tested*: Sweep threshold over [0.01, 0.05, 0.1, 0.2] and verify that the recovered coefficient of `y` in `dx/dt` is stable (varies < 0.1%) and the sparsity pattern matches the known Lorenz terms (only `x`, `y` active in first equation).
   - *Supporting evidence*: The paper does not report the threshold; Code 1 in the SI Appendix (not provided) would contain it. A threshold of 0.05 is standard in the SINDy community for polynomial libraries of this scale.

2. **Column normalization of Θ and X**
   - *Question*: Were the columns of Θ(X) normalized before regression? Were the state variables normalized?
   - *Assumption made*: Yes, both X and Θ columns are normalized (X by column standard deviation, Θ by column L2 norm), and derivatives are scaled by the same state standard deviations.
   - *How tested*: Run with and without normalization; check that the recovered coefficient of `y` changes by < 0.5% and that the condition number of Θ^TΘ improves with normalization.
   - *Supporting evidence*: The paper explicitly states "it may be helpful to normalize the columns of Θ(X), especially when entries of X are small" (p. 3). The Lorenz attractor spans O(10-30) in each coordinate, so entries are not extremely small, but normalization is standard practice for sparse regression with polynomial libraries.

3. **Inclusion of constant term in library**
   - *Question*: Does the polynomial library up to 5th order include a degree-0 (constant) column?
   - *Assumption made*: Yes, the library includes a constant column (1) as the first column, consistent with Eq. 2 and Fig. 1.
   - *How tested*: Compare sparsity pattern with and without constant term; the true Lorenz equations have no constant term, so the constant coefficient should be driven to zero by STLSQ. Verify it is zero in the recovered Ξ.
   - *Supporting evidence*: Eq. 2 shows Θ(X) = [1 | X | X^P2 | X^P3 | ... sin(X) | cos(X) | ...], explicitly listing a leading constant column.

4. **Choice of sparse regression algorithm (LASSO vs STLSQ)**
   - *Question*: Which sparse regression method was used for the Lorenz system results reported in the main text?
   - *Assumption made*: Sequential thresholded least-squares (STLSQ) as described in SI Appendix Code 1.
   - *How tested*: Implement both LASSO (with cross-validated λ) and STLSQ (with threshold=0.05); compare recovered coefficients and sparsity patterns. The method that yields the canonical Lorenz terms (x, y in dx/dt; x, y, xz in dy/dt; xy, z in dz/dt) with coefficients closest to (10, -10, 28, -1, -1, 1, -8/3) is likely the one used.
   - *Supporting evidence*: The paper presents LASSO as the primary convex method but notes it "may be computationally expensive for very large data sets" and introduces STLSQ as an alternative in Code 1. The Lorenz system (m ~ thousands, p=56) is small enough for LASSO, but STLSQ is the eponymous SINDy algorithm in the SI Appendix.

5. **Polynomial term ordering within degree**
   - *Question*: What is the exact column ordering of monomials within each polynomial degree?
   - *Assumption made*: Lexicographic order with `x > y > z` (i.e., for degree d, iterate a from d down to 0, b from d-a down to 0, c = d-a-b).
   - *How tested*: The target coefficient is identified by term name (`y`), not by index, so ordering only matters for reproducibility of the full Ξ matrix. Verify that the term `y` appears at the expected index (2) by printing term_names.
   - *Supporting evidence*: The paper does not specify ordering. Lexicographic with `x > y > z` is the conventional ordering in multivariate polynomial libraries (e.g., sklearn's PolynomialFeatures with order='lex').

6. **Maximum STLSQ iterations**
   - *Question*: How many iterations of the thresholding loop were run?
   - *Assumption made*: 20 iterations (or until support stabilizes, whichever comes first).
   - *How tested*: Monitor support size per iteration; confirm it stabilizes well before 20 iterations (typically 3-5 for this problem).
   - *Supporting evidence*: Not specified in paper. 20 is a conservative bound; STLSQ typically converges in few iterations.

7. **Derivative preprocessing**
   - *Question*: Were the supplied derivatives (dx, dy, dz) further filtered or smoothed before regression?
   - *Assumption made*: No additional filtering; the harness-supplied derivatives are used directly.
   - *How tested*: Compute the total variation of the supplied derivatives vs. a TV-denoised version; if TV is already low, filtering is unnecessary.
   - *Supporting evidence*: The paper describes TV regularization for cases where "only state data X are available, and Ẋ are obtained by differentiation." The harness explicitly provides derivative columns, so this step is already done (method unknown).

8. **Noise level and data generation parameters**
   - *Question*: What noise level, integration time span, time step, and initial condition were used for the specific run achieving 0.03% accuracy?
   - *Assumption made*: The harness generates `data.csv` with its own (undisclosed) parameters. The algorithm must work across a reasonable range of chaotic trajectory lengths and noise levels typical for Lorenz (e.g., dt=0.01, T=100, noise ~1-5% of signal std).
   - *How tested*: Not testable without the harness; the acceptance tolerance (0.03% relative) will validate end-to-end.
   - *Supporting evidence*: The paper gives canonical parameters (σ=10, β=8/3, ρ=28) and one initial condition (-8,7,27) but not the integration duration or sampling rate for the reported result. The SI Appendix Fig. S7 explores noise robustness but does not give the exact settings for the main text claim.