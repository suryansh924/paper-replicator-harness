## Equations / algorithm

1. **Data Generation**: Generate space-time data $u(x, t)$ for the Korteweg-de Vries (KdV) equation, $u_t + 6u u_x + u_{xxx} = 0$, over the spatial domain $x \in [-30, 30]$ with $n = 512$ grid points and temporal domain $t \in [0, 20]$ with $m = 201$ time steps, using multiple initial amplitudes to avoid ambiguity between the one-way wave equation and the full KdV equation.
2. **Numerical Differentiation**: Construct polynomial interpolation or finite difference methods to compute the time derivative $u_t$ and spatial derivatives ($u_x$, $u_{xxx}$, etc.) from the spatio-temporal grid data $U$.
3. **Library Construction**: Build a library of candidate linear and nonlinear terms $\Theta(U)$ containing polynomials of $u$ and its spatial derivatives up to desired orders (e.g., $1, u, u^2, u_x, u u_x, u_{xx}, u_{xxx}$, etc.). Each column of $\Theta$ represents a candidate function evaluated across all $mn$ space-time points.
4. **Sequential Threshold Ridge Regression (STRidge)**:
   - Solve the initial ridge regression problem: $\hat{\xi} = \arg\min_{\xi} \|\Theta \xi - u_t\|_{2}^{2} + \lambda \|\xi\|_{2}^{2}$
   - Apply hard thresholding based on a tolerance parameter `tol`: identify coefficients where $|\hat{\xi}_j| \ge \text{tol}$, and set the remaining coefficients to zero.
   - Recursively solve the restricted least squares problem on the active columns until convergence.
5. **Pareto Optimization**: Iterate over tolerances and regularization parameters to minimize the objective function combining residual error and complexity: $\arg\min_{\xi} \|\Theta \xi - u_t\|_{2}^{2} + \kappa(\Theta)\|\xi\|_{0}$.

## Build order

1. **Grid and Initial Condition Setup**: Implement the spatial domain $x \in [-30, 30]$ ($n=512$) and temporal domain $t \in [0, 20]$ ($m=201$), generating multi-soliton initial conditions with different amplitudes for the KdV system. Depends on: none.
2. **Derivative Computation Engine**: Implement numerical differentiation using polynomial interpolation to compute $u_t, u_x, u_{xx}, u_{xxx}$ from the grid data. Depends on Step 1.
3. **Library Matrix Constructor**: Assemble the library matrix $\Theta(U)$ containing polynomial and derivative candidate columns. Depends on Step 2.
4. **STRidge Solver**: Implement Algorithm 1 (STRidge) taking $\Theta$, $u_t$, $\lambda$, `tol`, and `iters` to output a sparse coefficient vector $\hat{\xi}$. Depends on Step 3.
5. **Final Candidate Extraction**: Execute the full PDE-FIND pipeline with parameter tuning to identify the active set and solve for the coefficient vector $\hat{\xi}$, and output the scalar value corresponding to the coefficient of the $u_{xxx}$ term in $\hat{\xi}$ as `candidate_result`. Depends on Step 4.

## Assumptions

- **Multiple Initial Amplitudes**: Assumes that combining trajectories from at least two different soliton amplitudes is performed to resolve the identifiability ambiguity between the advection equation and the KdV equation as described in the text.