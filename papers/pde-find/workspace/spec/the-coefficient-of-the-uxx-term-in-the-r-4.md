## Equations / algorithm

The Kuramoto-Sivashinsky (KS) system governing equation is given in Table I as:
$$u_t + uu_x + u_{xx} + u_{xxxx} = 0$$

The objective is to recover the coefficient of the $u_{xx}$ term equal to $1.0$ using the PDE-FIND sparse regression framework (STRidge algorithm):
1. **Data Collection**: Simulate or collect space-time data $u(x, t)$ on the spatial domain $x \in [0, 100]$ with $n = 1024$ grid points, and temporal domain $t \in [0, 100]$ with $m = 251$ time steps.
2. **Library Construction**: Build a candidate library $\Theta(U)$ containing polynomial and derivative terms up to appropriate orders (including $uu_x$, $u_{xx}$, $u_{xxxx}$, etc.). Derivatives are computed using polynomial interpolation or finite differences as described in the methodology.
3. **Sequential Threshold Ridge Regression (STRidge)**:
   Solve the sparse regression problem:
   $$\hat{\xi} = \arg\min_{\xi} \|\Theta(U)\xi - U_t\|_2^2 + \lambda \|\xi\|_2^2$$
   Iteratively apply hard thresholding based on a tolerance $\text{tol}$ to eliminate coefficients below threshold, as defined in Algorithm 1:
   $$\hat{\xi}_j = \begin{cases} \hat{\xi}_j, & |\hat{\xi}_j| \ge \text{tol} \\ 0, & |\hat{\xi}_j| < \text{tol} \end{cases}$$
   Refine $\lambda$ and $\text{tol}$ iteratively using condition-number-based regularization parameter selection (Pareto analysis via $\kappa(\Theta)$).

## Build order
1. Set up the space-time grid parameters ($x \in [0, 100], n = 1024, t \in [0, 100], m = 251$) and generate or load the space-time solution matrix $U$ of the Kuramoto-Sivashinsky equation.
2. Implement the numerical derivative module using polynomial interpolation across local spatial stencils to construct time derivative $U_t$ and spatial derivative columns ($u_x$, $u_{xx}$, $u_{xxxx}$, $uu_x$, etc.). Depends on Step 1.
3. Construct the library matrix $\Theta(U)$ by combining the computed derivative columns and polynomial nonlinearities. Depends on Step 2.
4. Implement the STRidge optimization algorithm (Algorithm 1) taking $\Theta$, $U_t$, $\lambda$, $\text{tol}$, and $\text{iters}$ as inputs to perform ridge regression with iterative hard thresholding. Depends on Step 3.
5. Execute the full PDE-FIND pipeline with parameter tuning (Pareto optimization balancing residual error and sparsity $\|\xi\|_0$) to yield the coefficient vector $\hat{\xi}$. Depends on Step 4.
6. Extract and output the recovered scalar value corresponding to the coefficient of the $u_{xx}$ term in $\hat{\xi}$ as `candidate_result`.

## Assumptions
- The default polynomial interpolation stencil width and degree for numerical differentiation of noisy or clean data are set following standard repository defaults (e.g., 5 to 9 points for polynomial fit), since specific stencil parameters are omitted in the main text.