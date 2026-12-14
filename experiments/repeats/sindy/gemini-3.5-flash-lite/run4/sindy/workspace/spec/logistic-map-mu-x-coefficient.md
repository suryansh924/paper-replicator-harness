## Equations / algorithm
The 1D logistic map with stochastic forcing is defined as:
$$x_{k+1} = \mu x_k(1 - x_k) + \eta_k = \mu x_k - \mu x_k^2 + \eta_k$$
To identify this parameterized system using SINDy, we formulate the sparse regression problem by augmenting the state dynamics with the parameter $\mu$ treated as a constant state ($\dot{\mu} = 0$, or in discrete time, $\mu_{k+1} = \mu_k$). For the logistic map expressed in discrete time, the update equation can be written in terms of a library of candidate functions $\Theta(X, \mu)$ containing polynomial terms in $x$ and $\mu$ (such as $x$, $\mu x$, $x^2$, $\mu x^2$, etc.):
$$X_{k+1} = \Theta(X_k, \mu_k) \Xi$$
where $X_{k+1}$ is the matrix of next-step states, and $\Xi$ is the sparse coefficient matrix to be solved via sparse regression (e.g., sequentially thresholded least-squares).

## Build order
1. Simulate or load stochastically forced logistic map trajectories sampled at 10 discrete parameter values of $\mu$ across the relevant range (relying on data generated as described in SI Appendix, section 4.4.1).
2. Construct the candidate library matrix $\Theta(X, \mu)$ consisting of polynomial functions up to appropriate order (including cross-terms like $\mu x$ and $\mu x^2$). Depends on step 1.
3. Construct the target matrix $X_{k+1}$ representing the state at the next time step. Depends on step 1.
4. Solve the sparse regression problem $X_{k+1} = \Theta(X, \mu)\Xi$ using sequential thresholded least-squares or LASSO to determine the sparse coefficient vectors $\xi_k$. Depends on steps 2 and 3.
5. Write out as `candidate_result` the coefficient of the $\mu x$ term in the recovered vector $\xi$ corresponding to the logistic map state equation.

## Assumptions
- The discrete parameter values of $\mu$ used for training data collection span the range shown in Figure 3 (sampled at 10 discrete values).
- The function library $\Theta(X, \mu)$ includes the necessary candidate terms $\mu x$ and $\mu x^2$ to capture the parameterized logistic map dynamics.