## Equations / algorithm

**1. Data loading**
Load `data.csv` with columns `t, x, y, z, dx, dy, dz`. Let `X = [x, y, z]` (shape `m × 3`) and `dx = dx` (shape `m × 1`).

**2. Library construction**
Build the polynomial library matrix `Θ(X) ∈ ℝ^{m × p}` containing all monomials in `(x, y, z)` up to total degree 5, including the constant term (degree 0). The columns are ordered lexicographically by exponent tuple `(i, j, k)` with `i + j + k ≤ 5`, i.e. `1, x, y, z, x², xy, xz, y², yz, z², x³, …, z⁵`. This yields `p = C(5+3, 3) = 56` columns.

**3. Column normalization**
Normalize each column of `Θ(X)` to unit ℓ₂-norm: `Θ_norm[:, j] = Θ(X)[:, j] / ‖Θ(X)[:, j]‖₂`. Store the norms `norm_j = ‖Θ(X)[:, j]‖₂` for later coefficient rescaling.

**4. Sparse regression (Sequential Thresholded Least-Squares)**
Solve for the coefficient vector `ξ ∈ ℝ^p` in the first row equation `dx = Θ_norm ξ` using the sequential thresholded least-squares algorithm (SI Appendix, Code 1):
- Initialize `ξ = (Θ_normᵀ Θ_norm)⁻¹ Θ_normᵀ dx` (ordinary least squares).
- Set threshold `λ = 0.05` (see Assumptions).
- Repeat until convergence (max 20 iterations):
  a. Identify small coefficients: `small = {j : |ξ_j| < λ}`.
  b. Set `ξ[small] = 0`.
  c. Re-solve least squares on the active set: `ξ[active] = (Θ_norm[:, active]ᵀ Θ_norm[:, active])⁻¹ Θ_norm[:, active]ᵀ dx`.
  d. If active set unchanged from previous iteration, break.

**5. Coefficient rescaling**
Rescale the identified coefficients to the original (unnormalized) library: `ξ_unscaled[j] = ξ[j] / norm_j` for all `j`.

**6. Target extraction**
The target is the coefficient of the `x` term (degree-1 monomial `x¹y⁰z⁰`) in the recovered `dx/dt` equation. In the lexicographic ordering, this is the second column (index 1, after the constant term). Output `candidate_result = ξ_unscaled[1]`.

## Build order

1. **Load data** — Read `data.csv`; verify columns `t, x, y, z, dx, dy, dz` exist and have equal length `m`. Depends on: nothing.
2. **Extract state and derivative** — Form `X = [x, y, z]` (`m × 3`) and `dx_vec = dx` (`m × 1`). Depends on: step 1.
3. **Build polynomial library** — Generate all exponent tuples `(i, j, k)` with `i+j+k ≤ 5` sorted lexicographically; evaluate each monomial on every row of `X` to form `Θ` (`m × 56`). Depends on: step 2.
4. **Normalize library columns** — Compute column norms `norm_j = ‖Θ[:, j]‖₂`; form `Θ_norm = Θ / norm_j` (broadcast). Depends on: step 3.
5. **Initial least-squares** — Compute `ξ = (Θ_normᵀ Θ_norm)⁻¹ Θ_normᵀ dx_vec`. Depends on: step 4.
6. **Sequential thresholding loop** — Iterate thresholding (λ=0.05) and re-fitting on active set until active set stabilizes or 20 iterations reached. Depends on: step 5.
7. **Rescale coefficients** — Compute `ξ_unscaled[j] = ξ[j] / norm_j` for all `j`. Depends on: steps 4 and 6.
8. **Extract target coefficient** — Identify column index for monomial `x` (exponent tuple `(1,0,0)`); output `candidate_result = ξ_unscaled[index_of_x]`. Depends on: steps 3 and 7.

## Assumptions

- **Threshold value λ = 0.05** for sequential thresholded least-squares. The paper does not specify the threshold used for the Lorenz example; this value is chosen as a typical default that yields sparse solutions for polynomial libraries of this scale. Sensitivity to λ should be checked by varying λ ∈ [0.01, 0.1] and verifying the identified active terms (especially the `x` term) remain stable.
- **Column normalization is applied**. The paper states "it may be helpful to normalize the columns of Θ(X), especially when entries of X are small, as discussed in the SI Appendix." We assume normalization was used for the Lorenz example; the rescaling step ensures the final coefficients are in the original units.
- **Library includes all monomials up to degree 5**. The paper says "polynomials Θ(X) in (x, y, z) up to fifth order" but does not explicitly list the cross-terms. Standard polynomial library construction includes all mixed terms; the lexicographic ordering is a deterministic convention.
- **Derivatives in data.csv are used directly**. The provided `dx, dy, dz` columns are described as "numerical and noisy"; the paper mentions total-variation denoising when derivatives are not available, but here they are supplied, so no additional filtering is applied.
- **Sequential thresholded least-squares (not LASSO) is the solver**. The paper presents both; Fig. 1 caption mentions "convex ℓ1 minimization" but the main text introduces the sequential thresholded alternative as computationally cheaper. The SI Appendix Code 1 (not shown) details the thresholded method; we assume it was used for the reported Lorenz result.
- **Convergence criterion: active-set stability**. The paper does not specify a stopping tolerance; we use active-set unchanged as the convergence test with a hard cap of 20 iterations.
- **The data.csv for this target uses the canonical Lorenz parameters (σ=10, β=8/3, ρ=28)**. The harness states system constants are "drawn at random for each run," but the acceptance rule expects -10.0, implying the canonical parameters are used for this specific target evaluation.

## Gaps

- The paper does not report the exact threshold λ used for the Lorenz system identification. The value 0.05 is a plausible default; a different λ could change the sparsity pattern and the recovered coefficient.
- The paper does not explicitly confirm column normalization was used for the Lorenz example, only that it "may be helpful." If normalization was not used, the coefficient values would differ.
- The paper does not specify the maximum iteration count or convergence tolerance for the sequential thresholding loop.
- The paper does not state whether the constant term (degree 0) is included in the library for the Lorenz example. The Lorenz equations have no constant term, but including it is standard practice; we include it.
- The noise level in the provided `dx, dy, dz` columns is not disclosed, which affects the optimal threshold choice.
- The paper's SI Appendix Code 1 (sequential thresholded least-squares) is not visible in the provided PDF; the algorithm above is reconstructed from the textual description and standard practice.