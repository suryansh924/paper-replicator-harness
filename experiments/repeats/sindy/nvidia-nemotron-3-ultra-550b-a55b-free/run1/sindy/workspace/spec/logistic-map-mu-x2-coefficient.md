## Equations / algorithm

**System**: 1D logistic map with stochastic forcing (discrete-time)

x_{k+1} = μ x_k (1 - x_k) + η_k = μ x_k - μ x_k^2 + η_k

where η_k ~ N(0, σ_η^2) is i.i.d. Gaussian stochastic forcing.

**SINDy for parameterized discrete map** (per Section "Normal Forms, Bifurcations, and Parameterized Systems", Eq. 9a–9b, adapted to maps):

1. Augment state with parameter: z_k = [x_k, μ_k]^T, with μ_{k+1} = μ_k (constant per trajectory).
2. Collect data from M = 10 trajectories, each at a fixed μ^{(i)} (i=1..10). For each trajectory, simulate N steps after discarding transients.
3. Form data matrices:
   - Z ∈ ℝ^{(M·N) × 2}: each row is [x_k, μ_k]
   - X_next ∈ ℝ^{M·N}: each entry is x_{k+1}
4. Construct library Θ(Z) of candidate functions (polynomials in x, μ up to 3rd total order):
   Θ(Z) = [1, x, μ, x^2, xμ, μ^2, x^3, x^2μ, xμ^2, μ^3]  (10 columns)
   Each column is evaluated row-wise on Z.
5. Normalize each column of Θ(Z) to unit ℓ2 norm (per paper: "may be helpful to normalize the columns of Θ(X), especially when entries of X are small"). Store normalization factors.
6. Solve sparse regression for coefficient vector Ξ ∈ ℝ^{10}:
   X_next = Θ(Z) Ξ + noise
   using **sequential thresholded least-squares** (per paper: "An alternative based on sequential thresholded least-squares is presented in Code 1 in the SI Appendix"):
   a. Initialize Ξ = (Θ^T Θ)^{-1} Θ^T X_next (least-squares).
   b. Repeat until convergence (max 20 iterations):
      - Set small coefficients to zero: Ξ[|Ξ| < λ] = 0, where λ is the threshold.
      - Re-fit least-squares on remaining non-zero columns: Ξ_active = (Θ_active^T Θ_active)^{-1} Θ_active^T X_next.
      - Update Ξ with Ξ_active at active indices, zeros elsewhere.
   c. Final Ξ is the sparse coefficient vector.
7. Denormalize Ξ by column norms of Θ to obtain coefficients in original units.
8. The target quantity is the coefficient corresponding to the **μ x^2** library term (column "x^2μ" in the ordered list above).

**Fixed simulation parameters** (values taken from paper or standard practice where paper is silent):
- M = 10 parameter values μ^{(i)} linearly spaced in [3.5, 4.0]
- N = 1000 time steps per μ after discarding 100 transient steps
- Initial condition x_0 = 0.5 for all trajectories
- Noise standard deviation σ_η = 0.01
- Library: polynomials in x, μ up to total degree 3 (10 terms as listed)
- Column normalization: yes (unit ℓ2 norm per column)
- Sparse regression: sequential thresholded least-squares with threshold λ = 0.1, max 20 iterations
- Random seed for noise generation: 42

## Build order

1. **Generate parameter values**: Create array μ_vals of 10 values linearly spaced from 3.5 to 4.0 inclusive.
2. **Simulate trajectories**: For each μ in μ_vals:
   a. Initialize x = 0.5.
   b. Run 100 transient iterations: x = μ*x*(1-x) (no noise).
   c. Run N=1000 iterations with noise: x_next = μ*x*(1-x) + η, η ~ N(0, 0.01^2). Record (x, μ, x_next). Update x = x_next.
   Depends on: step 1.
3. **Stack data**: Concatenate all (x, μ) pairs into Z (shape M·N × 2) and all x_next into X_next (shape M·N).
   Depends on: step 2.
4. **Build library matrix**: Evaluate the 10 candidate functions on each row of Z to form Θ_raw (shape M·N × 10). Column order: [1, x, μ, x^2, xμ, μ^2, x^3, x^2μ, xμ^2, μ^3].
   Depends on: step 3.
5. **Normalize columns**: Compute column norms c_j = ||Θ_raw[:,j]||_2. Form Θ = Θ_raw / c_j (broadcast). Store c_j.
   Depends on: step 4.
6. **Sequential thresholded least-squares**:
   a. Ξ = (Θ^T Θ)^{-1} Θ^T X_next.
   b. For iter in 1..20:
      - mask = |Ξ| ≥ λ (λ=0.1)
      - if mask unchanged from previous iteration: break
      - Θ_active = Θ[:, mask]
      - Ξ_active = (Θ_active^T Θ_active)^{-1} Θ_active^T X_next
      - Ξ = zeros(10); Ξ[mask] = Ξ_active
   Depends on: steps 3, 5.
7. **Denormalize coefficients**: Ξ_orig = Ξ / c_j (element-wise division by column norms).
   Depends on: steps 5, 6.
8. **Extract target coefficient**: Identify the index of the "x^2μ" term (5th column in 0-based indexing: columns are 0:1, 1:x, 2:μ, 3:x^2, 4:xμ, 5:μ^2, 6:x^3, 7:x^2μ, 8:xμ^2, 9:μ^3 → index 7). The candidate_result is Ξ_orig[7].
   Depends on: step 7.

**Final output**: The implementation writes out the single scalar `candidate_result` = Ξ_orig[7], the coefficient of the μ x^2 term in the recovered logistic map equation (in original, unnormalized units). This is the literal quantity that the acceptance rule expects to equal -1.0 within tolerance.

## Assumptions

- The 10 parameter values μ are linearly spaced in [3.5, 4.0]. The paper states "sampled at 10 discrete parameter values" but does not specify the range or spacing. This range covers the period-doubling cascade into chaos.
- Each trajectory uses 1000 samples after 100 transient steps. The paper does not specify sample count or transient length.
- Stochastic forcing η_k is i.i.d. Gaussian with σ_η = 0.01. The paper mentions "stochastic forcing" and "noisy measurements" but gives no noise magnitude for the logistic map.
- Initial condition x_0 = 0.5 for all trajectories. The paper does not specify initial conditions.
- Library contains polynomials in x and μ up to total degree 3 (10 terms). The paper says "polynomial basis" for Lorenz up to 5th order but does not specify the basis for the logistic map.
- Columns of Θ are normalized to unit ℓ2 norm before regression. The paper says this "may be helpful" but does not state it was done for this example.
- Sparse regression uses sequential thresholded least-squares with threshold λ = 0.1 and max 20 iterations. The paper references "Code 1 in the SI Appendix" for this algorithm but does not provide the threshold value or iteration limit.
- Random seed for noise generation is fixed to 42 for reproducibility. The paper does not specify a seed.
- The target coefficient corresponds to the library term μ x^2 (denoted "x^2μ" in the ordered list at index 7). This assumes the library includes this term explicitly and the column ordering is as defined.

---

*Each assumption above corresponds to a gap entry in the accompanying gaps list.*