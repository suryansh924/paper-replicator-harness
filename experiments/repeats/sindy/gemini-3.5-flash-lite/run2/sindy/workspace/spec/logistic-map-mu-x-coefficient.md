## Equations / algorithm
To identify the dynamics of the 1D logistic map with stochastic forcing using SINDy, consider the parameterized dynamical system augmented with the constant parameter equation:
$$\dot{x} = f(x, \mu)$$
$$\dot{\mu} = 0$$
For discrete-time systems or map-based formulations presented in the text, the logistic map update is given by:
$$x_{k+1} = \mu x_k (1 - x_k) + \eta_k$$
which expanded gives:
$$x_{k+1} = \mu x_k - \mu x_k^2 + \eta_k$$
Expressed in the SINDy regression framework, we construct a data matrix of states $X$ and a library of candidate nonlinear functions $\Theta(X)$ including polynomial terms in $x$ and parameter $\mu$ (e.g., constants, $x$, $\mu$, $x^2$, $x\mu$, etc.). The sparse coefficients $\Xi$ are determined by solving the sparse regression problem:
$$X' = \Theta(X)\Xi$$
via sequential thresholded least-squares or $\ell_1$-regularization (LASSO), where each column $\xi_k$ represents sparse coefficients for the governing equations.

## Build order
1. Simulate or load stochastically forced logistic map trajectories sampled at $10$ discrete parameter values of $\mu$ (depending on the stochastic forcing magnitude and sampling schedule).
2. Construct the data matrices $X$ (states $x_k$) and $X'$ (next-states $x_{k+1}$) or derivatives across the sampled parameter values $\mu$.
3. Build the candidate library matrix $\Theta(X)$ containing polynomial functions of $x$ and the bifurcation parameter $\mu$ up to appropriate polynomial degrees (including cross-terms like $\mu x$ and $\mu x^2$).
4. Perform sparse regression (sequential thresholded least-squares) on the system $X' = \Theta(X)\Xi$ to solve for the coefficient matrix $\Xi$.
5. Extract and output the coefficient of the $\mu x$ term in the recovered sparse coefficient vector for the logistic map equation as `candidate_result`.

## Assumptions
- The stochastic forcing magnitude $\eta_k$ and the specific distribution/variance are assumed to match standard implementation choices when not fully parameterized in the main text body (referencing SI Appendix, Appendix C).
- The precise threshold value used in the sequential thresholded least-squares regression to zero out small coefficients is set according to standard SINDy tuning practice to achieve the desired sparse recovery.