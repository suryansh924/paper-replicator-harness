## Equations / algorithm

**System**: 1D logistic map with stochastic forcing (discrete-time)

x_{k+1} = μ x_k (1 - x_k) + η_k

where η_k ~ N(0, σ_noise^2) i.i.d. Gaussian noise.

**SINDy for parameterized discrete maps** (per paper Section "Normal Forms, Bifurcations, and Parameterized Systems" and Eq. 9):

1. **Data generation**
   - Choose 10 parameter values μ_1, ..., μ_10 spanning the bifurcation regime (paper: "sampled at 10 discrete parameter values")
   - For each μ_i:
     * Initialize x_0 ∈ (0,1) (e.g., x_0 = 0.1)
     * Iterate map for N_transient steps to discard transients
     * Collect M subsequent iterates: (x_k, μ_i, x_{k+1}) for k = 1..M
   - Pool all data across μ values into matrices:
     X_state ∈ ℝ^{10M × 1} (column of x_k values)
     X_param ∈ ℝ^{10M × 1} (column of corresponding μ_i values)
     X_next  ∈ ℝ^{10M × 1} (column of x_{k+1} values)

2. **Library construction** Θ(X_state, X_param) ∈ ℝ^{10M × p}
   - Candidate functions: polynomials in (x, μ) up to total degree 3 (since true dynamics contain μ·x and μ·x^2 terms)
   - Explicit column order (matching paper's polynomial basis convention Eq. 2):
     [1, x, μ, x^2, x·μ, μ^2, x^3, x^2·μ, x·μ^2, μ^3]
   - p = 10 columns
   - Each row j: Θ_j = [1, x_j, μ_j, x_j^2, x_j·μ_j, μ_j^2, x_j^3, x_j^2·μ_j, x_j·μ_j^2, μ_j^3]

3. **Column normalization** (paper: "may be helpful to normalize the columns of Θ(X), especially when entries of X are small")
   - Compute column norms: c_i = ||Θ[:,i]||_2 for i=1..p
   - Θ_norm = Θ · diag(1/c_i)
   - Store c_i for later coefficient rescaling

4. **Sparse regression** (paper: LASSO or sequential thresholded least-squares from SI Appendix Code 1)
   - Solve for coefficient vector ξ ∈ ℝ^p:
     X_next = Θ_norm ξ + noise
   - **Method**: Sequential thresholded least-squares (STLSQ) as primary (paper presents as alternative to LASSO for large data; here data is small but STLSQ is standard in SINDy code)
     * Initialize ξ = (Θ_norm^T Θ_norm)^{-1} Θ_norm^T X_next (OLS)
     * Repeat for max_iter = 20 iterations:
       - Small coefficients: |ξ_i| < threshold → set ξ_i = 0
       - Regress on remaining non-zero columns: ξ_active = (Θ_active^T Θ_active)^{-1} Θ_active^T X_next
       - Update ξ with ξ_active at active indices, zeros elsewhere
       - If support unchanged for 2 consecutive iterations, break
     * Threshold = 0.05 (typical default in SINDy literature; paper does not specify)
   - **Alternative** (if STLSQ fails): LASSO with λ = 0.01 (paper does not specify λ)

5. **Coefficient rescaling**
   - ξ_true = ξ ./ c  (element-wise division by column norms)

6. **Target extraction**
   - Identify column index corresponding to μ·x term (5th column in library order above)
   - candidate_result = ξ_true[5]

## Build order

1. **Define simulation parameters**: μ_values (10 values), σ_noise, N_transient, M, x_0
2. **Generate trajectory data**: For each μ, simulate logistic map, collect (x_k, μ, x_{k+1}) tuples
3. **Pool data**: Stack into X_state, X_param, X_next matrices (10M rows each)
4. **Construct library Θ**: Evaluate 10 polynomial basis functions at each (x_k, μ_k)
5. **Normalize library columns**: Compute column norms, scale Θ, store norms
6. **Sparse regression**: Run STLSQ (or LASSO) on (Θ_norm, X_next) to obtain sparse ξ
7. **Rescale coefficients**: ξ_true = ξ ./ column_norms
8. **Extract target coefficient**: candidate_result = ξ_true[index_of_μx_term]

## Assumptions

- The 10 μ values are linearly spaced in [3.5, 4.0] (covers period-doubling cascade to chaos; paper shows bifurcation diagram in Fig. 3)
- Noise magnitude σ_noise = 0.01 (small stochastic forcing; paper says "stochastically forced trajectory" and "noisy measurements" but gives no magnitude)
- Transient discard N_transient = 1000, samples per μ M = 500 (paper says "a handful of parameter values" and "trajectory is sampled" but gives no counts)
- Library includes polynomials up to total degree 3 in (x, μ) (true dynamics are degree 2 in x, degree 1 in μ; degree 3 captures μ·x^2)
- Sequential thresholded least-squares with threshold=0.05, max_iter=20 (paper references "Code 1 in SI Appendix" but does not give threshold)
- Columns of Θ are normalized before regression (paper says "may be helpful" and SI Appendix likely does this)
- Initial condition x_0 = 0.1 for all μ (standard for logistic map)
- Random seed fixed for reproducibility (paper does not specify seed)

The FINAL build-order step (step 8) writes out **the coefficient of the μ·x term in the recovered Ξ vector after column-norm rescaling** as `candidate_result`. This is the literal scalar that the acceptance rule expects to equal 1.0 within tolerance.