## Equations / algorithm
1. Consider the Nonlinear Schrödinger (NLS) equation governed by the target system:
   $$i u_t + \frac{1}{2} u_{xx} + |u|^2 u = 0$$
2. Collect spatial and temporal data $u(x, t)$ on the domain $x \in [-5, 5]$ with $n = 512$ spatial points and time $t \in [0, \pi]$ with $m = 501$ time points.
3. Construct a library of candidate linear and nonlinear terms $\Theta(U, Q)$, including derivatives such as $u_{xx}$ and nonlinearities such as $|u|^2 u$, evaluated across all grid points.
4. Formulate the sparse regression problem using Sequential Threshold Ridge Regression (STRidge):
   $$\hat{\xi} = \arg\min_{\xi} \|\Theta(U, Q)\xi - i u_t\|_2^2 + \lambda \|\xi\|_2^2$$
   combined with hard thresholding via Algorithm 1 to eliminate terms with coefficients below a chosen tolerance $\text{tol}$.
5. Iterate STRidge to refine coefficients and identify the sparse vector $\hat{\xi}$ containing the active terms for the NLS equation.

## Build order
1. Implement the spatial grid ($x \in [-5, 5], n = 512$) and temporal grid ($t \in [0, \pi], m = 501$) and generate or load the space-time dataset $u(x, t)$ for the NLS system.
2. Implement numerical differentiation routines using polynomial interpolation to compute time derivatives ($u_t$) and spatial derivatives ($u_{xx}$, etc.) from the sampled data matrix $u(x, t)$.
3. Build the candidate library $\Theta(U, Q)$ comprising potential terms including spatial derivatives and nonlinearities like $|u|^2 u$.
4. Implement the STRidge algorithm (Algorithm 1) incorporating ridge regression ($\ell_2$ regularization) followed by thresholding to determine the sparse coefficient vector $\hat{\xi}$.
5. Execute the sparse regression pipeline on the NLS dataset to solve for the active coefficients and write out as `candidate_result` the recovered coefficient of the $u_{xx}$ term in the recovered NLS equation.

## Assumptions
- The ridge regression regularization parameter $\lambda$ and hard thresholding tolerance $\text{tol}$ in STRidge are chosen via default hyperparameter selection (or parameter sweep) to correctly isolate the active terms without prior noise corruption unless specified.