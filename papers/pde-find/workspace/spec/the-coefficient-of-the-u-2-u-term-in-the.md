## Equations / algorithm

The target governing equation is the Nonlinear Schrödinger (NLS) equation, given in Table I as:
$$i u_t + \frac{1}{2} u_{xx} + |u|^2 u = 0$$
which can be rearranged for time-derivative estimation as:
$$u_t = \frac{i}{2} u_{xx} + i |u|^2 u$$

1. **Data Generation**: Simulate the NLS equation on the spatial domain $x \in [-5, 5]$ with $n = 512$ grid points, over time $t \in [0, \pi]$ with $m = 501$ time steps.
2. **Library Construction**: Construct the library matrix $\Theta(U, Q)$ containing candidate linear and nonlinear terms up to a chosen polynomial and derivative degree (including $u_{xx}$ and $|u|^2 u$). Each column of $\Theta$ represents a candidate term evaluated across all space-time grid points $U \in \mathbb{C}^{mn}$.
3. **Derivative Estimation**: Compute numerical derivatives (such as $u_t$ and $u_{xx}$) using polynomial interpolation across spatial and temporal points.
4. **Sparse Regression (STRidge)**:
   Execute Algorithm 1 (STRidge) to solve for the sparse coefficient vector $\hat{\xi}$:
   $$\hat{\xi} = \arg \min_{\xi} \| \Theta \xi - u_t \|_2^2 + \lambda \| \xi \|_2^2$$
   Iteratively apply hard thresholding with tolerance $\text{tol}$ to eliminate coefficients below the threshold, updating the active set recursively until convergence.

## Build order
1. Implement the NLS data generator using specified grid parameters ($x \in [-5, 5], n = 512, t \in [0, \pi], m = 501$). Depends on no prior modules.
2. Implement numerical differentiation routines using polynomial interpolation to compute $u_t$ and spatial derivatives like $u_{xx}$ from the generated space-time grid data. Depends on Step 1.
3. Construct the candidate library $\Theta(U, Q)$ incorporating linear and nonlinear terms, specifically including $u_{xx}$ and $|u|^2 u$. Depends on Step 2.
4. Implement the Sequential Threshold Ridge Regression (STRidge) algorithm (Algorithm 1) taking $\Theta$, $u_t$, $\lambda$, $\text{tol}$, and $\text{iters}$ as inputs. Depends on Step 3.
5. Execute the full PDE-FIND discovery pipeline on the NLS dataset to solve for the sparse coefficient vector $\hat{\xi}$. Write out the scalar value corresponding to the coefficient of the $|u|^2 u$ term in the recovered NLS equation vector $\hat{\xi}$ as `candidate_result`.

## Assumptions
The exact ridge regression regularization parameter $\lambda$ and hard threshold tolerance $\text{tol}$ for the STRidge algorithm are not explicitly specified in Table I for the NLS equation. It is assumed that standard default values (e.g., $\lambda = 0.1$ or tuned via Pareto cross-validation against the reported condition number penalty $\kappa(\Theta)$) are used to isolate the active terms correctly.