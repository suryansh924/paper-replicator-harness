## Equations / algorithm

1. Consider the parameterized 1D logistic map with stochastic forcing:
   $$x_{k+1} = \mu x_k (1 - x_k) + \eta_k$$
   which expands to the polynomial form:
   $$x_{k+1} = \mu x_k - \mu x_k^2 + \eta_k$$

2. To identify parameterized dynamics via SINDy, append the parameter to the state vector following equations 9a and 9b:
   $$\dot{x} = f(x, \mu)$$
   $$\dot{\mu} = 0$$
   For discrete-time mapping, formulate the system analogously where the transition from step $k$ to $k+1$ is modeled by constructing data matrices $X$ and $X'$ (or $X_{k}$ and $X_{k+1}$) incorporating both state measurements $x_k$ and parameter values $\mu_k$.

3. Construct a candidate library of nonlinear functions $\Theta(X)$ comprising polynomial terms in $x$ and $\mu$ (e.g., constant, $x$, $\mu$, $x^2$, $\mu x$, $\mu x^2$, etc.).

4. Solve the sparse regression problem using sequential thresholded least-squares (or $\ell_1$-regularized LASSO optimization):
   $$X' = \Theta(X) \Xi$$
   where $\Xi$ is the matrix of sparse coefficients.

5. Extract the specific coefficient corresponding to the $\mu x^2$ term in the recovered equation for $x_{k+1}$.

## Build order

1. **Data Generation Module**: Simulate the stochastically forced 1D logistic map across 10 discrete parameter values of $\mu$ to generate time-series trajectories including state snapshots $x_k$ and known parameter values $\mu_k$. Depends on no prior modules.
2. **Library Construction Module**: Build the candidate function library $\Theta(X)$ containing polynomial combinations of $x$ and $\mu$ up to required degrees (including cross-terms like $\mu x$ and $\mu x^2$). Depends on step 1.
3. **Sparse Regression Solver**: Implement sequential thresholded least-squares or LASSO regression to solve $X' = \Theta(X)\Xi$ for sparse coefficient matrix $\Xi$. Depends on step 2.
4. **Target Extraction**: Isolate and output the scalar coefficient of the $\mu x^2$ term from the identified coefficient vector corresponding to the logistic map equation. Depends on step 3.

## Assumptions

- It is assumed that the discrete-time SINDy formulation uses the exact library terms expanded from $\mu x_k (1 - x_k) = \mu x_k - \mu x_k^2$, specifically including $\mu x^2$ as a candidate function in $\Theta(X)$.