## Equations / algorithm

**Data loading**
- Load `data.csv` with columns: `t, x, y, z, dx, dy, dz` (header row present).
- Let `m` be the number of rows (time samples).
- Form state matrix `X ∈ ℝ^{m×3}` where each row is `[x(t_i), y(t_i), z(t_i)]`.
- Form derivative vector `ẋ ∈ ℝ^m` from the `dx` column (target is the first row equation).

**Library construction Θ(X)**
- Build a library matrix `Θ ∈ ℝ^{m×p}` containing all polynomial monomials in `(x, y, z)` up to total degree 5.
- Order of columns (lexicographic by total degree, then by variable order x, y, z):
  1. Constant term: `1`
  2. Linear: `x, y, z`
  3. Quadratic: `x², xy, xz, y², yz, z²`
  4. Cubic: `x³, x²y, x²z, xy², xyz, xz², y³, y²z, yz², z³`
  5. Quartic: all 15 monomials of total degree 4
  6. Quintic: all 21 monomials of total degree 5
- Total columns `p = 1 + 3 + 6 + 10 + 15 + 21 = 56`.
- Each column `j` is evaluated on every row of `X` to form `Θ_{ij}`.

**Column normalization**
- Normalize each column of `Θ` to unit ℓ₂ norm: `Θ_norm[:,j] = Θ[:,j] / ‖Θ[:,j]‖₂`.
- Store the norms `norm_j = ‖Θ[:,j]‖₂` for later coefficient rescaling.

**Sequential Thresholded Least Squares (STLSQ) for dx/dt**
- Target vector: `y = ẋ` (the `dx` column).
- Initialize coefficient vector `ξ ∈ ℝ^p` by ordinary least squares: `ξ = (Θ_norm^T Θ_norm)^{-1} Θ_norm^T y`.
- Set threshold `λ = 0.1` (see Assumptions).
- Set max iterations `max_iter = 20` (see Assumptions).
- For `iter = 1 … max_iter`:
  1. Identify small coefficients: `small = {j : |ξ_j| < λ}`.
  2. If `small` is empty, break.
  3. Set `ξ_j = 0` for all `j ∈ small`.
  4. Re-solve least squares on the remaining (non-zero) columns:
     - Let `active = {j : ξ_j ≠ 0}`.
     - `ξ_active = (Θ_norm[:,active]^T Θ_norm[:,active])^{-1} Θ_norm[:,active]^T y`.
     - Update `ξ[active] = ξ_active`.
- After convergence, rescale coefficients to original library scaling:
  `ξ_final[j] = ξ[j] / norm_j` for all `j`.

**Extract target coefficient**
- The column corresponding to the `x` term is the 2nd column of `Θ` (index 1 in 0-based indexing, after the constant term).
- The target scalar is `ξ_final[1]` (coefficient of `x` in the recovered `dx/dt` equation).

## Build order

1. **Load data** — Read `data.csv`; verify columns `t,x,y,z,dx,dy,dz` exist and have equal length `m`. Depends on: nothing (first step).
2. **Construct library Θ** — Generate all 56 polynomial monomials up to degree 5 in `(x,y,z)` evaluated on the `m` samples. Depends on: step 1 (needs `X`).
3. **Normalize library columns** — Compute ℓ₂ norm of each column, divide column by its norm, store norms. Depends on: step 2 (needs `Θ`).
4. **Form target vector** — Extract `dx` column as `y`. Depends on: step 1.
5. **Initial OLS fit** — Compute `ξ = (Θ_norm^T Θ_norm)^{-1} Θ_norm^T y`. Depends on: steps 3 and 4.
6. **STLSQ thresholding loop** — Iterate thresholding (λ=0.1) and re-fitting on active set up to 20 iterations or until no coefficients fall below threshold. Depends on: step 5 (initial ξ).
7. **Rescale coefficients** — Divide each `ξ_j` by the stored column norm `norm_j` to obtain `ξ_final` in original units. Depends on: steps 3 and 6.
8. **Extract coefficient of x** — Identify the library column for the monomial `x` (2nd column, index 1). Output `candidate_result = ξ_final[1]`. Depends on: step 7.

## Assumptions

- The STLSQ threshold `λ = 0.1` is used. The paper does not specify the threshold value for the Lorenz example; this value is chosen as a typical default for normalized libraries in the SINDy literature (e.g., the reference SINDy code uses 0.1–0.5).
- The STLSQ maximum iteration count is 20. The paper's SI Appendix Code 1 is not provided; 20 iterations is sufficient for convergence on a 56-column library.
- Column normalization uses ℓ₂ norm. The paper states "we may normalize the columns of Θ(X)" but does not specify the norm; ℓ₂ is standard in regression contexts.
- The library includes a constant term (1) and all monomials up to total degree 5. The paper says "polynomials Θ(X) in (x, y, z) up to fifth order" without enumerating terms; the full polynomial basis up to degree 5 is the standard interpretation.
- The data.csv derivatives (dx, dy, dz) are used directly without additional filtering. The paper mentions total variation regularization for denoising derivatives when only state data is available, but the harness supplies pre-computed numerical derivatives.
- The coefficient of `x` corresponds to the second library column (after the constant term). This assumes the lexicographic ordering described in the library construction section.
- The tolerance in the acceptance rule (0.03% relative accuracy) is interpreted as applying to the final extracted coefficient compared to -10.0; no additional scaling or transformation is applied.

---

The above assumptions correspond to the gaps entries below.