## Equations / algorithm

To recover the coefficient of the $u_{xx}$ term in Burgers' equation, we apply the PDE-FIND algorithm (Sequential Threshold Ridge Regression, STRidge) as described in the paper.

1. **Data Generation**: Burgers' equation is given by:
   $$u_t + uu_x - \epsilon u_{xx} = 0$$
   with $\epsilon = 0.1$. The spatio-temporal domain is defined as $x \in [-8, 8]$ with $n = 256$ spatial points, and $t \in [0, 10]$ with $m = 101$ temporal points.

2. **Library Construction $\Theta(U)$**:
   Construct a library of candidate linear and nonlinear terms and partial derivatives up to appropriate polynomial and derivative orders (e.g., polynomials up to degree 2 in $u$ and derivatives up to order 2, including $u, u_x, u_{xx}, uu_x, uu_{xx}$, etc.).

3. **Derivative Estimation**:
   Compute numerical derivatives (such as $u_t$ and spatial derivatives) using polynomial interpolation or finite differences on the grid data.

4. **STRidge Optimization**:
   Solve the sparse regression problem iteratively using Algorithm 1:
   $$\hat{\xi} = \arg\min_{\xi} \| \Theta(U)\xi - u_t \|_{2}^{2} + \lambda \|\xi\|_{0}$$
   by solving ridge regression subproblems, thresholding coefficients below a tolerance $\text{tol}$, and repeating recursively until active coefficients stabilize.

## Build order

1. **Step 1**: Set up the spatiotemporal grid $x \in [-8, 8]$ ($n=256$) and $t \in [0, 10]$ ($m=101$), and generate or load the simulated space-time data $u(x,t)$ for Burgers' equation with $\epsilon = 0.1$.
2. **Step 2**: Implement the numerical derivative routine using polynomial interpolation to compute $u_t$ and spatial derivatives ($u_x$, $u_{xx}$, etc.) across the grid.
3. **Step 3**: Build the candidate library matrix $\Theta(U)$ combining polynomial terms of $u$ and its spatial derivatives.
4. **Step 4**: Implement the STRidge algorithm (Algorithm 1) taking $\Theta(U)$, $u_t$, penalty parameter $\lambda$, and tolerance `tol` as inputs to perform sparse regression.
5. **Step 5**: Execute the regression on the Burgers' dataset to identify the active terms and output the numerical coefficient of the $u_{xx}$ term from the resulting coefficient vector $\hat{\xi}$ as `candidate_result`.

## Assumptions

- The specific noise level assumed for the baseline deterministic recovery is zero noise (no-noise column of Table I), and default regularization parameters ($\lambda$ and `tol`) for STRidge are chosen within standard operating ranges to correctly identify the sparsity pattern and parameter values.