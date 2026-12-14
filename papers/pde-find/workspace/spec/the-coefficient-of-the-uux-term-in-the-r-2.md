## Equations / algorithm

1. Consider the Burgers equation from Table I of the paper: $u_t + uu_x - \nu u_{xx} = 0$, or equivalently $u_t = -uu_x + \nu u_{xx}$, where the coefficient of the $uu_x$ term is $1.0$ (matching the sign convention in the library form $u_t = \Theta(U, Q)\xi$).
2. Spatial domain: $x \in [-8, 8]$ discretized with $n = 256$ spatial points. Temporal domain: $t \in [0, 10]$ with $m = 101$ time points.
3. Construct the candidate library matrix $\Theta(U)$ containing polynomials of $u$ and its spatial derivatives up to appropriate orders (e.g., $1, u, u^2, u_x, uu_x, u_{xx}, \dots$).
4. Compute time derivative $u_t$ and spatial derivatives using polynomial interpolation (or finite differences as described in the text/supplementary methods).
5. Solve the sparse regression problem using Sequential Threshold Ridge Regression (STRidge, Algorithm 1):
   $$\hat{\xi} = \arg\min_{\xi} \|\Theta\xi - u_t\|_2^2 + \lambda \|\xi\|_2^2$$
   followed by hard thresholding with tolerance $\text{tol}$ to eliminate coefficients below threshold, iterating until convergence.
6. Select the optimal sparse vector $\hat{\xi}$ minimizing the penalized objective with $\kappa(\Theta)$ condition number penalty (Eq. 3).

## Build order

1. **Data Generation / Loading**: Simulate or load the Burgers equation dataset on the spatial grid $x \in [-8, 8]$ ($n=256$) and time grid $t \in [0, 10]$ ($m=101$). Depends on no prior steps.
2. **Derivative Computation**: Compute numerical derivatives ($u_t$, $u_x$, $u_{xx}$) using polynomial interpolation across the spatial-temporal grid. Depends on Step 1.
3. **Library Construction**: Build the candidate library matrix $\Theta(U)$ incorporating terms such as $u_x$, $uu_x$, $u_{xx}$, etc. Depends on Step 2.
4. **STRidge Optimization**: Implement the STRidge algorithm (Algorithm 1) with ridge regression, thresholding, and iterative sparsification to solve for candidate coefficients $\hat{\xi}$. Depends on Step 3.
5. **Candidate Result Extraction**: Write out the recovered numerical value corresponding to the coefficient of the $uu_x$ term in the identified coefficient vector $\hat{\xi}$.