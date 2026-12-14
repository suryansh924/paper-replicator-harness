## Equations / algorithm
1. Consider the reaction-diffusion system from Table I:
   $$\begin{aligned}
   u_t &= 0.1 \nabla^2 u + \lambda(A) u - \omega(A) v \\
   v_t &= 0.1 \nabla^2 v + \omega(A) u + \lambda(A) v
   \end{aligned}$$
   where $A^2 = u^2 + v^2$, $\omega = -\beta A^2$, $\lambda = 1 - A^2$.
2. Spatial domain: $x, y \in [-10, 10]$ with $n = 256$ spatial grid points per dimension (total $256 \times 256$).
3. Temporal domain: $t \in [0, 10]$ with $m = 201$ time points.
4. Subsampling: $1.14\%$ of the available space-time grid data is randomly selected for the regression problem.
5. Noise level: $0.5\%$ additive Gaussian noise is applied to the data snapshots.
6. Library construction ($\Theta$): Construct a library of candidate linear and nonlinear terms up to a chosen polynomial degree in $u, v$ and their spatial derivatives ($u_x, u_y, u_{xx}, u_{yy}$, etc.).
7. Sparse regression via STRidge (Algorithm 1): Solve iteratively using sequential threshold ridge regression to identify the sparse coefficient vector $\xi$ minimizing:
   $$\hat{\xi} = \arg\min_{\xi} \| \Theta(U, V) \xi - U_t \|_2^2 + \kappa(\Theta) \|\xi\|_0$$
   with tolerance and $\lambda$ parameters tuned via Pareto analysis.

## Build order
1. Simulate or load the reaction-diffusion system on $x, y \in [-10, 10]$ ($n=256$) for $t \in [0, 10]$ ($m=201$). Depends on no prior steps.
2. Apply $0.5\%$ additive Gaussian noise and perform random spatial-temporal subsampling keeping $1.14\%$ of the dataset. Depends on Step 1.
3. Compute numerical derivatives (using polynomial interpolation or finite differences with SVD filtering) and construct the candidate library matrix $\Theta$ and time-derivative vector $U_t$. Depends on Step 2.
4. Execute the STRidge sparse regression algorithm to determine the active terms and their coefficients in vector $\xi$. Depends on Step 3.
5. Extract and output the recovered scalar coefficient corresponding to the $\nabla^2 u$ (i.e., $u_{xx} + u_{yy}$) term in the recovered $u$ equation as `candidate_result`. Depends on Step 4.