## Equations / algorithm
The governing equation for the Kuramoto-Sivashinsky (KS) system in Table I is:
$$u_t + uu_x + u_{xx} + u_{xxxx} = 0$$

The PDE-FIND discovery framework constructs a data matrix $\Theta(U)$ containing candidate linear and nonlinear spatial derivative terms up to desired polynomial and derivative orders. For the KS system, $\Theta$ includes terms such as $u, u_x, u_{xx}, u_{xxx}, u_{xxxx}, uu_x, u^2 u_x$, etc.

The sparse regression is solved via Sequential Threshold Ridge Regression (STRidge, Algorithm 1):
$$\hat{\xi} = \arg \min_{\xi} \| \Theta \xi - u_t \|_2^2 + \lambda \|\xi\|_2^2$$
followed by hard thresholding coefficients below a tolerance $\text{tol}$, iterating until active terms stabilize.

## Build order
1. Generate or load space-time simulation data for the Kuramoto-Sivashinsky equation on the domain $x \in [0, 100]$ with $n=1024$ spatial points and $t \in [0, 100]$ with $m=251$ time snapshots (depends on numerical PDE solver configuration).
2. Compute numerical derivatives of $u(x, t)$ with respect to time ($u_t$) and space ($u_x, u_{xx}, u_{xxxx}$, etc.) using polynomial interpolation or finite differences (depends on Step 1).
3. Construct the candidate library matrix $\Theta(U)$ containing polynomial and derivative terms, including the $uu_x$ nonlinear term column (depends on Step 2).
4. Execute the STRidge sparse regression algorithm using $\Theta$ and $u_t$ to obtain the recovered coefficient vector $\hat{\xi}$ (depends on Step 3).
5. Extract and output the scalar value corresponding to the coefficient of the $uu_x$ term in the recovered KS equation vector $\hat{\xi}$ as `candidate_result` (depends on Step 4).

## Assumptions
- It is assumed that the clean data case from Table I (no noise) is evaluated using the exact grid parameters specified ($x \in [0, 100], n=1024, t \in [0, 100], m=251$) without added artificial noise.