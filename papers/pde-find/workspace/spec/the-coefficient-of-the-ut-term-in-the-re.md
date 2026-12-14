## Equations / algorithm

1. Consider the Korteweg-deVries (KdV) equation governing the unidirectional propagation of shallow water waves:
   \[ u_t + 6 u u_x + u_{xxx} = 0 \]
2. Data collection domain and discretization: Spatial domain $x \in [-30, 30]$ with $n = 512$ grid points; temporal domain $t \in [0, 20]$ with $m = 201$ time snapshots. Multiple initial conditions (differing soliton amplitudes) are combined to construct the data matrix.
3. Build the candidate library $\Theta(U)$ containing polynomial and derivative terms up to desired polynomial and derivative orders (including $u$, $u_x$, $u u_x$, $u_{xxx}$, etc.) evaluated across all $m \times n$ space-time grid points.
4. Compute numerical time derivative $U_t$ and spatial derivatives using polynomial interpolation on spatial snapshots.
5. Solve the sparse regression problem using Sequential Threshold Ridge Regression (STRidge, Algorithm 1 in the paper):
   \[ \hat{\xi} = \arg \min_{\xi} \| \Theta \xi - U_t \|_{2}^{2} + \lambda \| \xi \|_{2}^{2} \]
   followed by hard thresholding coefficients below tolerance $\text{tol}$, iterating recursively until convergence of active coefficients.
6. Optimize the objective function balancing residual error and model complexity via Pareto analysis:
   \[ \hat{\xi} = \arg \min_{\xi} \| \Theta(U) \xi - U_t \|_{2}^{2} + \kappa(\Theta) \| \xi \|_{0} \]

## Build order

1. Implement a mesh generator and initial condition builder for the KdV multi-soliton solutions over spatial domain $x \in [-30, 30]$ ($n = 512$) and time domain $t \in [0, 20]$ ($m = 201$). Depends on: nothing.
2. Implement numerical differentiation routines using polynomial interpolation to compute $U_t$, $U_x$, $U_{xxx}$, and nonlinear products like $U U_x$ from the simulated space-time snapshots. Depends on step 1.
3. Construct the candidate library matrix $\Theta(U)$ by flattening and concatenating columns corresponding to candidate PDE terms ($1, u, u_x, u u_x, u_{xx}, u_{xxx}, \dots$). Depends on step 2.
4. Implement Algorithm 1 (STRidge: ridge regression with iterative hard thresholding based on parameters $\lambda$ and $\text{tol}$). Depends on step 3.
5. Implement the outer Pareto optimization loop (minimizing residual plus $\kappa(\Theta)\|\xi\|_0$) to select optimal sparsity parameters $\lambda$ and $\text{tol}$. Depends on step 4.
6. Execute the complete pipeline on the KdV multi-amplitude dataset and write out the resulting scalar value: the recovered coefficient of the $u u_x$ term in the identified KdV equation. Depends on step 5.