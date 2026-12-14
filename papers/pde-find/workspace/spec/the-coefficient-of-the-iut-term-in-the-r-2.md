## Equations / algorithm

1. Consider the nonlinear Schrödinger (NLS) equation governing complex field $u(x, t)$:
   $$i u_t + \frac{1}{2} u_{xx} + |u|^2 u = 0$$
   which can be written in time-derivative form as:
   $$u_t = i \left( \frac{1}{2} u_{xx} + |u|^2 u \right)$$
2. Discretization and Data Collection: Spatial domain $x \in [-5, 5]$ with $n = 512$ grid points; temporal domain $t \in [0, \pi]$ with $m = 501$ time points.
3. Build the candidate library $\Theta(U, Q)$ consisting of polynomial terms in $u$, its complex conjugate, and its spatial derivatives (e.g., $u$, $u^2$, $u_{xx}$, $|u|^2 u$, etc.).
4. Compute numerical derivatives using polynomial interpolation on spatial and temporal grids.
5. Solve the sparse regression problem using Sequential Threshold Ridge Regression (STRidge, Algorithm 1 in the paper):
   $$\hat{\xi} = \arg\min_{\xi} \| \Theta(U, Q) \xi - U_t \|_2^2 + \lambda \| \xi \|_0$$
   where thresholding parameter $\text{tol}$ and regularization $\lambda$ are iteratively adjusted to select the sparsest active terms.

## Build order

1. Set up the space-time grid ($x \in [-5, 5], n = 512$ and $t \in [0, \pi], m = 501$) and generate or load the NLS space-time dataset $u(x,t)$.
2. Implement polynomial interpolation differentiation to compute partial derivatives like $u_t$, $u_{xx}$, and nonlinear terms like $|u|^2 u$.
3. Construct the library matrix $\Theta(U, Q)$ incorporating all candidate linear and nonlinear terms for the NLS system.
4. Implement the STRidge algorithm (ridge regression combined with iterative hard thresholding based on tolerance).
5. Run the sparse regression procedure on the NLS library and data to yield the recovered coefficient vector $\hat{\xi}$.
6. Extract and write out as `candidate_result` the numerical coefficient corresponding to the $i u_t$ term (or equivalently, the coefficient of the $i$-scaled time derivative / corresponding governing term equation normalization as specified by the NLS row in Table I, specifically the target coefficient value supporting the NLS equation recovery equal to 1.0).

## Assumptions

- The noise level for the primary target verification is set to 0% (no noise case from Table I), as the baseline entry expects exact recovery matching the theoretical PDE coefficient.