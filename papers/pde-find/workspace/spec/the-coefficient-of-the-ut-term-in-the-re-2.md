## Equations / algorithm
The Burgers' equation considered is given in Table I as:
$$u_t + uu_x - \epsilon u_{xx} = 0$$
where the governing PDE form can also be written in terms of time derivative extraction as:
$$u_t = -uu_x + \epsilon u_{xx}$$
Here, the target of interest is the coefficient of the $u_t$ term in the recovered PDE representation, which corresponds to the unit scaling of the time derivative term $u_t = 1.0 \cdot u_t$.

The PDE-FIND discovery pipeline proceeds as follows:
1. **Data Generation**: Simulate or load space-time data $u(x, t)$ for the Burgers' system over the spatial domain $x \in [-8, 8]$ with $n = 256$ spatial grid points and temporal domain $t \in [0, 10]$ with $m = 101$ time points.
2. **Library Construction ($\Theta$)**: Construct a library of candidate spatial and nonlinear terms $\Theta(U)$ containing polynomials of $u$ and its spatial derivatives up to a chosen polynomial degree and derivative order (e.g., constant, $u$, $u^2$, $u_x$, $u_{xx}$, $uu_x$, etc.).
3. **Numerical Differentiation**: Compute partial derivatives (such as $u_t$, $u_x$, $u_{xx}$) using polynomial interpolation across neighboring spatial/temporal points (or finite differences as appropriate).
4. **Sequential Threshold Ridge Regression (STRidge)**:
   Solve the sparse regression problem iteratively using Algorithm 1:
   $$\hat{\xi} = \arg\min_{\xi} \| \Theta \xi - u_t \|_2^2 + \lambda \| \xi \|_2^2$$
   followed by hard thresholding of coefficients below a tolerance $\text{tol}$, refitting on the active set recursively until convergence.

## Build order
1. Implement the spatio-temporal grid setup for Burgers' equation with $x \in [-8, 8]$ ($n = 256$) and $t \in [0, 10]$ ($m = 101$).
2. Implement the numerical derivative computation routines (using polynomial interpolation or finite differences) to evaluate $u_t$, $u_x$, and $u_{xx}$ across the grid.
3. Build the candidate term library matrix $\Theta(U)$ containing columns for terms like $1$, $u$, $u^2$, $u_x$, $u_{xx}$, $uu_x$, etc.
4. Implement the STRidge sparse regression algorithm (Algorithm 1) taking $\Theta$, $u_t$, $\lambda$, $\text{tol}$, and $\text{iters}$ as inputs.
5. Execute the STRidge regression pipeline on the Burgers' dataset to solve for the sparse coefficient vector $\xi$.
6. Extract and output the recovered numerical coefficient corresponding to the $u_t$ term (i.e., the coefficient multiplying $u_t$ in the normalized equation form $u_t = \xi_{u_t}$ or equivalent representation) as `candidate_result`.

## Assumptions
- The differentiation method uses standard polynomial interpolation across local stencils as specified in the text when explicit analytical derivatives are absent.