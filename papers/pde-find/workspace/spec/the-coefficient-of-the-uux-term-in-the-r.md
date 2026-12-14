## Equations / algorithm
To recover the Korteweg-de Vries (KdV) equation, we collect spatial-temporal data $u(x, t)$ over the domain $x \in [-30, 30]$ with $n = 512$ spatial grid points and $t \in [0, 20]$ with $m = 201$ temporal snapshots. To resolve the ambiguity of single-soliton solutions (which satisfy the linear wave equation), data from multiple initial amplitudes or multi-soliton solutions are compiled into the space-time grid.

1. **Numerical Differentiation**: Compute partial derivatives of $u(x, t)$ with respect to $t$ ($u_t$) and $x$ ($u_x$, $u_{xx}$, $u_{xxx}$) using polynomial interpolation across local spatial and temporal neighborhoods.
2. **Library Construction**: Construct a candidate library matrix $\Theta(U)$ whose columns consist of polynomial and derivative terms up to desired degree and order (including $u$, $u_x$, $uu_x$, $u_{xx}$, $u_{xxx}$, etc.). The full system relates the time derivative to the library via:
   $$U_t = \Theta(U) \xi$$
3. **Sequential Threshold Ridge Regression (STRidge)**:
   Execute Algorithm 1 to find sparse coefficient vector $\xi$:
   $$\hat{\xi} = \arg \min_{\xi} \| \Theta \xi - U_t \|_2^2 + \lambda \| \xi \|_2^2$$
   Iteratively apply a hard thresholding operator with tolerance $\text{tol}$ to set small coefficients to zero, refitting on the active set until convergence:
   - Ridge regression step: solve normal equations or use least squares with $\lambda \| \xi \|_2^2$ penalty.
   - Thresholding: $\hat{\xi}_j = 0$ if $|\hat{\xi}_j| < \text{tol}$.
   - Repeat on active columns until support stabilizes.

## Build order
1. Set up the space-time grid with $x \in [-30, 30]$, $n = 512$, $t \in [0, 20]$, $m = 201$, and generate the KdV soliton dataset.
2. Implement polynomial interpolation-based derivative estimation to compute $U_t$, $U_x$, $U_{xx}$, and $U_{xxx}$ across the grid.
3. Build the library matrix $\Theta(U)$ incorporating candidate terms including $uu_x$ and $u_{xxx}$ (depending on step 2).
4. Implement the STRidge algorithm (Algorithm 1) taking $\Theta$, $U_t$, $\lambda$, $\text{tol}$, and $\text{iters}$ as inputs.
5. Execute the sparse regression pipeline on the assembled library to obtain the sparse coefficient vector $\hat{\xi}$.
6. Write out the numerical value of the coefficient corresponding to the $uu_x$ term in the recovered $\hat{\xi}$ vector as `candidate_result`.

## Assumptions
- The ridge regression penalty parameter $\lambda$ and threshold tolerance $\text{tol}$ in STRidge are assumed to be set to standard small default values (e.g., $\lambda = 10^{-5}$, $\text{tol} = 0.1$) suitable for clean or low-noise data recovery.