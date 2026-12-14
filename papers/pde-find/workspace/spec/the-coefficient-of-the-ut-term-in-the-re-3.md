## Equations / algorithm
1. Consider the Kuramoto-Sivashinsky (KS) governing equation from Table I:
   $$u_t + uu_x + u_{xx} + u_{xxxx} = 0$$
2. Construct space-time grid data: spatial domain $x \in [0, 100]$ with $n = 1024$ grid points, and temporal domain $t \in [0, 100]$ with $m = 251$ time snapshots.
3. Compute numerical derivatives of the data $u(x, t)$ using polynomial interpolation (or finite differences as described in the methodology).
4. Build the candidate library $\Theta(U)$ containing polynomial and spatial derivative terms up to appropriate orders, including $u$, $u_x$, $u_{xx}$, $u_{xxx}$, $u_{xxxx}$, $uu_x$, etc.
5. Solve the sparse regression problem using Sequential Threshold Ridge Regression (STRidge, Algorithm 1):
   $$\hat{\xi} = \arg\min_{\xi} \|\Theta(U)\xi - U_t\|_2^2 + \lambda \|\xi\|_2^2$$
   followed by hard thresholding with tolerance $\text{tol}$ to eliminate coefficients below the threshold, iterating until convergence.
6. Identify the active terms corresponding to the KS equation terms ($u_t$, $uu_x$, $u_{xx}$, $u_{xxxx}$). Specifically, extract the coefficient multiplying the $u_t$ term (or normalize such that the coefficient of $u_t$ is 1.0).

## Build order
1. Set up the spatial grid ($x \in [0, 100], n = 1024$) and temporal grid ($t \in [0, 100], m = 251$), and generate or load the space-time numerical simulation data $u(x, t)$ for the Kuramoto-Sivashinsky system.
2. Implement the numerical derivative routine using polynomial interpolation over local neighborhoods to compute $u_t$, $u_x$, $u_{xx}$, $u_{xxxx}$, and nonlinear products like $uu_x$ across the grid.
3. Construct the library matrix $\Theta(U)$ by assembling the flattened columns of all candidate derivative and nonlinear terms evaluated on the $1024 \times 251$ spatiotemporal grid.
4. Implement Algorithm 1 (STRidge), taking $\Theta$, $U_t$, ridge parameter $\lambda$, hard-thresholding tolerance $\text{tol}$, and iteration count, solving the ridge regression and iteratively zeroing out small coefficients.
5. Run the STRidge discovery pipeline on the KS library data to obtain the sparse coefficient vector $\hat{\xi}$, and output the recovered coefficient value corresponding to the $u_t$ term as `candidate_result`.

## Assumptions
- The precise time-stepping solver, initial condition, and numerical scheme used to generate the initial KS simulation data are not explicitly specified in the paper; it is assumed that standard pseudospectral time-integration (e.g., ETDRK4) of the KS equation on $x \in [0, 100]$ with $n=1024$ and $t \in [0, 100]$ with $m=251$ produces the requisite space-time dataset.