## Equations / algorithm

1. **Load data**  
   Read `data.csv` with columns `t, x, y, z, dx, dy, dz`.  
   Let `X = [x, y, z]` (size `m × 3`) and `Xdot = [dx, dy, dz]` (size `m × 3`).

2. **Construct polynomial library Θ(X) up to 5th order**  
   Build a matrix `Theta` of size `m × p` whose columns are all monomials in `(x, y, z)` of total degree 0 through 5, ordered lexicographically by total degree then by `x` exponent, `y` exponent, `z` exponent.  
   Explicitly, the columns are:
   - Degree 0: `1`
   - Degree 1: `x, y, z`
   - Degree 2: `x^2, x*y, x*z, y^2, y*z, z^2`
   - Degree 3: `x^3, x^2*y, x^2*z, x*y^2, x*y*z, x*z^2, y^3, y^2*z, y*z^2, z^3`
   - Degree 4: all 15 monomials of total degree 4
   - Degree 5: all 21 monomials of total degree 5
   Total `p = 1 + 3 + 6 + 10 + 15 + 21 = 56` columns.
   The column for `y` is the 3rd column (0-indexed column 2).

3. **Normalize library columns (optional, see Assumptions)**  
   If normalizing: compute column norms `norm_j = ||Theta[:, j]||_2` for each column `j`, then set `Theta_norm[:, j] = Theta[:, j] / norm_j`.  
   Store `norm_j` to rescale coefficients later.

4. **Sparse regression for dx/dt (first row equation)**  
   Target vector `b = dx` (size `m`).  
   Use **Sequential Thresholded Least Squares (STLSQ)** as described in the paper's SI Appendix Code 1:
   - Initialize `xi = (Theta^T Theta)^{-1} Theta^T b` (or `Theta_norm` if normalized).
   - Set threshold `λ = 0.1` (see Assumptions).
   - Iterate until convergence (max 20 iterations or no change in support):
     a. `small = |xi| < λ`
     b. `xi[small] = 0`
     c. Re-solve least squares on the remaining (non-zero) columns: `xi[~small] = (Theta_active^T Theta_active)^{-1} Theta_active^T b`
   - If columns were normalized, rescale: `xi_final = xi / norm` (element-wise).

5. **Extract the coefficient of y**  
   The recovered coefficient for `y` in the `dx/dt` equation is `xi_final[2]` (the entry corresponding to the `y` column in the library).

## Build order

1. **Load and parse data.csv** → produces arrays `t, x, y, z, dx, dy, dz`.
2. **Build polynomial library Θ(X) up to 5th order** → produces `Theta (m×56)` and a mapping from column index to monomial (needed to identify the `y` column). Depends on step 1.
3. **Decide and apply column normalization** → produces `Theta_norm` (or `Theta` if not normalizing) and `norms`. Depends on step 2.
4. **Run STLSQ on the first row (dx/dt)** → produces sparse coefficient vector `xi (56,)`. Depends on step 3.
5. **Rescale coefficients if normalization was used** → produces `xi_final`. Depends on step 4.
6. **Extract the coefficient at the index corresponding to monomial `y`** → produces scalar `candidate_result`. This is the coefficient of `y` in the recovered `dx/dt` equation. Depends on step 5.

## Assumptions

- **STLSQ threshold λ = 0.1**: The paper does not specify the threshold value for sequential thresholded least-squares (only references "Code 1 in the SI Appendix"). A value of 0.1 is a common default in SINDy implementations (e.g., PySINDy) and works for the Lorenz system with polynomial libraries.  
- **Column normalization is applied**: The paper states "it may be helpful to normalize the columns of Θ(X), especially when entries of X are small". The Lorenz state variables range roughly in [-20, 20], so normalization is not strictly necessary but is commonly done in practice to improve conditioning. We assume it is applied.  
- **Polynomial library includes constant term and all monomials up to 5th order**: The paper writes Θ(X) = [1 | X | X^P2 | X^P3 | ⋯] and "polynomials Θ(X) in (x, y, z) up to fifth order". We include all 56 monomials.  
- **STLSQ is used (not LASSO)**: The paper mentions both LASSO and "an alternative based on sequential thresholded least-squares" (SI Appendix Code 1). Since Code 1 is explicitly referenced for the algorithm, we use STLSQ.  
- **Convergence: max 20 iterations or support unchanged**: The paper does not specify stopping criteria. 20 iterations is more than enough for this small problem; support stability is the natural criterion.  
- **The `y` column is the 3rd column (0-indexed 2)**: Determined by the lexicographic ordering of monomials (degree 0: 1; degree 1: x, y, z). This ordering is standard and matches the paper's notation Θ(X) = [1 | X | ...] where X = [x, y, z].

## Gaps

- The paper does not state the STLSQ threshold λ. We assume 0.1 based on common practice.  
- The paper does not explicitly confirm column normalization was used for the Lorenz example (only says "may be helpful"). We assume it is used.  
- The paper does not specify the maximum number of STLSQ iterations or the exact convergence tolerance. We assume 20 iterations with support-change stopping.  
- The paper does not specify the exact monomial ordering within each degree. We assume lexicographic (x > y > z) which is standard.  
- The paper does not state whether the constant term (1) is included in the library for the Lorenz example, but the general formulation Θ(X) = [1 | X | X^P2 | ...] includes it. We include it.

The final scalar `candidate_result` is **the coefficient of the `y` term in the recovered `dx/dt` equation (i.e., the entry in the sparse coefficient vector for the first row corresponding to the library column for the monomial `y`)**. This is the direct analog of σ in the Lorenz equation `dx/dt = σ(y - x)`.