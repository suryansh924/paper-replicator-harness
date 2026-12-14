## Equations / algorithm

**Lorenz system (true dynamics, unknown to the method):**
\begin{align}
\dot{x} &= \sigma(y - x) \\
\dot{y} &= x(\rho - z) - y = \rho x - xz - y \\
\dot{z} &= xy - \beta z
\end{align}
The target is the coefficient of the $xz$ term in the $\dot{y}$ equation, which is $-1$ in the true system.

**Data provided (data.csv):**
Columns: `t, x, y, z, dx, dy, dz` where `dx, dy, dz` are numerical derivatives (noisy).

**Library construction $\Theta(X)$:**
Construct a matrix $\Theta \in \mathbb{R}^{m \times p}$ where each row corresponds to a time snapshot and each column is a candidate function. Use all polynomial terms in $(x, y, z)$ up to total degree 5:
\begin{align}
\Theta(X) = [1,\; x,\; y,\; z,\; x^2,\; xy,\; xz,\; y^2,\; yz,\; z^2,\; x^3,\; x^2y,\; x^2z,\; xy^2,\; xyz,\; xz^2,\; y^3,\; y^2z,\; yz^2,\; z^3,\; \dots,\; z^5]
\end{align}
Include all monomials $x^i y^j z^k$ with $i+j+k \le 5$. Order columns lexicographically by total degree then by $x$ exponent then $y$ exponent. The constant term (degree 0) is included as the first column.

**Column normalization:**
Normalize each column of $\Theta$ to unit $\ell_2$ norm: $\tilde{\Theta}_{:,j} = \Theta_{:,j} / \|\Theta_{:,j}\|_2$. Store the norms $n_j = \|\Theta_{:,j}\|_2$ for later coefficient rescaling.

**Sparse regression (Sequential Thresholded Least-Squares — STLSQ):**
For each target derivative $\dot{x}_k \in \{\texttt{dx}, \texttt{dy}, \texttt{dz}\}$:
1. Initialize coefficient vector $\xi^{(0)}$ by ordinary least squares: $\xi^{(0)} = \arg\min_{\xi} \|\tilde{\Theta}\xi - \dot{x}_k\|_2^2$.
2. For iteration $i = 1, 2, \dots$ until convergence:
   a. Threshold: set $\xi^{(i)}_j = 0$ for all $j$ where $|\xi^{(i-1)}_j| < \lambda$.
   b. Re-fit: solve least squares on the remaining (non-zero) coefficients:
      $\xi^{(i)}_{\text{active}} = \arg\min_{\xi_{\text{active}}} \|\tilde{\Theta}_{\text{active}}\xi_{\text{active}} - \dot{x}_k\|_2^2$.
   c. If the support (set of non-zero indices) does not change from previous iteration, stop.
3. Rescale coefficients to original library scale: $\Xi_k = \xi^{(final)} ./ n$ (element-wise division by column norms).

**Threshold $\lambda$:** Use $\lambda = 0.05$ (fixed, not cross-validated).

**Target extraction:**
From the recovered coefficient vector for $\dot{y}$ (i.e., the column of $\Xi$ corresponding to `dy`), find the entry corresponding to the $xz$ library column (degree 2, monomial $x^1 y^0 z^1$). That scalar is the candidate result.

## Build order

1. **Load data**: Read `data.csv` into arrays `t, x, y, z, dx, dy, dz`. Verify all columns have same length $m$ and no NaN values.
2. **Construct library $\Theta$**: Build matrix of all monomials $x^i y^j z^k$ with $i+j+k \le 5$ evaluated at each of the $m$ snapshots. Column 0 = constant 1. Total columns $p = \binom{5+3}{3} = 56$.
3. **Normalize library columns**: Compute column norms $n_j = \|\Theta_{:,j}\|_2$. Form $\tilde{\Theta}_{:,j} = \Theta_{:,j} / n_j$ (if $n_j > 0$, else leave as zeros).
4. **STLSQ for $\dot{y}$**: Apply the sequential thresholded least-squares algorithm to target vector `dy` using normalized library $\tilde{\Theta}$ and threshold $\lambda = 0.05$. Obtain sparse coefficient vector $\xi_y$ on normalized scale.
5. **Rescale coefficients**: Compute $\Xi_y = \xi_y ./ n$ (element-wise). This gives coefficients for the original (unnormalized) library.
6. **Identify $xz$ column index**: Determine the column index $j_{xz}$ corresponding to monomial $x^1 z^1$ (i.e., $i=1, j=0, k=1$, total degree 2). In lexicographic ordering by total degree then $x$ then $y$, this is the 7th column (0-indexed: 6) after constant, x, y, z, x^2, xy.
7. **Extract target coefficient**: `candidate_result = Xi_y[j_xz]`. Write this single scalar to output.

## Assumptions

- The polynomial library includes all monomials up to total degree 5 (56 terms) as implied by "polynomials in (x, y, z) up to fifth order" on page 4. The paper does not explicitly list the monomials or confirm the constant term is included; we assume it is.
- Column normalization is applied before sparse regression, as the paper states "it may be helpful to normalize the columns of $\Theta(X)$, especially when entries of X are small" (page 2). The paper does not state whether this was done for the Lorenz example; we assume yes.
- The sparse regression method is the sequential thresholded least-squares (STLSQ) referenced as "Code 1 in the SI Appendix" (page 2), not LASSO. The paper does not provide the SI Appendix code; we implement the standard STLSQ algorithm with a fixed threshold.
- The threshold $\lambda = 0.05$ is chosen as a typical value for this method; the paper does not specify the threshold used for the Lorenz system.
- The derivatives `dx, dy, dz` in data.csv are used directly without additional filtering (e.g., total variation denoising). The paper mentions TV regularization for cases where derivatives are not available, but here they are provided (albeit noisy).
- The data.csv contains a single trajectory with sufficient duration and sampling to identify the dynamics; the paper uses parameters $\sigma=10, \beta=8/3, \rho=28$ and initial condition $(-8,7,27)$ but the harness draws constants randomly, so we do not use those values.
- The coefficient of $xz$ in the $\dot{y}$ equation is identified from the STLSQ output on the `dy` target; we assume the correct term is selected (non-zero) and its coefficient is the desired scalar.
- The tolerance in the acceptance rule (0.03% relative accuracy per paper) will be applied by the harness; we output the raw coefficient.

---

**Note on gaps**: The paper is silent on the exact STLSQ threshold, whether column normalization was used for this example, whether the constant term is in the library, and whether any pre-filtering of the provided noisy derivatives is performed. The assumptions above are standard practice for SINDy and are defensible given the paper's general description, but the exact coefficient may be sensitive to these choices. The 0.03% accuracy claim suggests the method is robust when settings match the authors' implementation.