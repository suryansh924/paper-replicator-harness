## Equations / algorithm

1. **Reaction-Diffusion System Definition**: Consider the coupled reaction-diffusion equations for state variables $u(x, y, t)$ and $v(x, y, t)$ as specified in Table I:
   $$\begin{aligned}
   u_t &= 0.1 \nabla^2 u + \lambda(A)u - \omega(A)v \\
   v_t &= 0.1 \nabla^2 v + \omega(A)u + \lambda(A)v
   \end{aligned}$$
   where $A^2 = u^2 + v^2$, $\omega = -\beta A^2$, and $\lambda = 1 - A^2$.

2. **Data Generation & Sampling**: Simulate the system on a 2D spatial domain $x, y \in [-10, 10]$ with $n = 256$ spatial points along each dimension and temporal domain $t \in [0, 10]$ with $m = 201$ time points. Subsample 1.14% of the available spatial-temporal data points for the regression procedure. Add $0.5\%$ white Gaussian noise to the sampled data.

3. **Library Construction ($\Theta$)**: Construct a library of candidate linear and nonlinear terms up to a chosen polynomial degree and derivative order in $u$ and $v$ (e.g., constants, $u, v, u^2, uv, v^2, \nabla^2 u, \nabla^2 v, u^3, u^2v$, etc.) evaluated across all selected spatio-temporal measurement points, forming the matrix $\Theta(U, V)$.

4. **Derivative Estimation**: Compute numerical partial derivatives (such as $u_t$, $v_t$, $\nabla^2 u$, $\nabla^2 v$) using polynomial interpolation across neighboring spatial and temporal points.

5. **Sparse Regression via STRidge**: Solve for the sparse coefficient vectors $\xi_u$ and $\xi_v$ corresponding to $u_t = \Theta \xi_u$ and $v_t = \Theta \xi_v$ using Sequential Threshold Ridge Regression (STRidge, Algorithm 1):
   $$\hat{\xi} = \arg\min_{\xi} \|\Theta \xi - u_t\|_2^2 + \lambda \|\xi\|_2^2$$
   combined with iterative hard thresholding (tolerance $\text{tol}$ and updating active set recursively until convergence).

## Build order

1. **Domain and Grid Setup**: Initialize the spatial grid ($x, y \in [-10, 10]$, $n=256$) and time vector ($t \in [0, 10]$, $m=201$). Depends on nothing.
2. **PDE Simulator**: Implement the numerical solver for the reaction-diffusion system to generate high-resolution spatio-temporal snapshots of $u(x, y, t)$ and $v(x, y, t)$. Depends on Step 1.
3. **Data Subsampling and Noise Addition**: Extract 1.14% of the simulated data points and add $0.5\%$ additive white Gaussian noise. Depends on Step 2.
4. **Derivative and Library Matrix Construction**: Compute numerical derivatives using polynomial interpolation and assemble the candidate library matrix $\Theta(U, V)$. Depends on Step 3.
5. **Sparse Regression Execution**: Run the STRidge algorithm on the constructed library and derivative targets ($v_t$) to identify active terms and their coefficients. Depends on Step 4.
6. **Result Extraction**: Write out as `candidate_result` the numerical coefficient multiplying the $\nabla^2 v$ term in the recovered $v$ equation (i.e., the entry in the recovered coefficient vector corresponding to $\nabla^2 v$ in $v_t = \Theta \xi_v$). Depends on Step 5.

## Assumptions

* **Polynomial interpolation parameters**: Assumed standard local polynomial degrees and stencil sizes for spatial/temporal derivatives when not explicitly itemized in Table I text beyond mentioning polynomial interpolation.
* **STRidge hyperparameters**: Assumed standard initialization values for ridge penalty parameter $\lambda$ and tolerance decrements in STRidge iterations to achieve the parameter accuracy reported for the reaction-diffusion system.