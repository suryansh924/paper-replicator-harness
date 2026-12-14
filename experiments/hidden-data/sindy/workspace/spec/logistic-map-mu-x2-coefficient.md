## Equations / algorithm

1. Consider the 1D logistic map with stochastic forcing:
   $$x_{k+1} = \mu x_k(1 - x_k) + \eta_k$$
   where $\mu$ is a bifurcation parameter and $\eta_k$ represents stochastic forcing/noise.
2. Expand the right-hand side using a candidate library of functions $\Theta(X, \mu)$ containing polynomial terms in $x$ and combinations with $\mu$ (e.g., constant, $x$, $x^2$, $\mu$, $\mu x$, $\mu x^2$, etc.) up to the appropriate polynomial degree.
3. Formulate the sparse regression problem (SINDy) to discover the governing coefficient vector $\xi$:
   $$X' = \Theta(X, \mu) \xi$$
   where $X$ represents the state data at step $k$, $X'$ represents the state data at step $k+1$, and $\Theta$ is evaluated over the measurements sampled across $10$ discrete parameter values of $\mu$.
4. Solve for the sparse coefficient vector $\xi$ using sequential thresholded least-squares or LASSO regression to enforce parsimony, ensuring that terms with coefficients below a determined sparsification threshold are pruned.

## Build order

1. **Data Generation**: Simulate the stochastically forced 1D logistic map across 10 discrete parameter values of $\mu$, collecting time-series snapshot pairs $(x_k, x_{k+1})$. Depends on nothing.
2. **Library Construction**: Build the candidate function library matrix $\Theta(X, \mu)$ incorporating polynomial terms of $x$ and cross-terms with $\mu$. Depends on step 1.
3. **Sparse Regression**: Implement sequential thresholded least-squares regression to solve $X' = \Theta(X, \mu) \xi$ for the sparse coefficient vector $\xi$. Depends on step 2.
4. **Scalar Extraction**: Extract and write out the numerical coefficient corresponding specifically to the $\mu x^2$ term in the recovered logistic map equation as `candidate_result`. Depends on step 3.

## Assumptions

- It is assumed that the candidate function library $\Theta(X, \mu)$ explicitly includes the $\mu x^2$ term (along with $\mu x$, $x$, $x^2$, etc.) to correctly model the expanded parameterized logistic map dynamics.