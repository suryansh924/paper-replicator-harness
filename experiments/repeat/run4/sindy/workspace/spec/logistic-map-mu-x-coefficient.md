## Equations / algorithm
To recover the parameterized logistic map dynamics via SINDy, consider the stochastically forced 1D logistic map equation:
$$x_{k+1} = \mu x_k (1 - x_k) + \eta_k$$
which expands to:
$$x_{k+1} = \mu x_k - \mu x_k^2 + \eta_k$$

The system is sampled at $10$ discrete parameter values of $\mu$. To frame this in the SINDy sparse regression framework, we construct data matrices where the state vector includes the parameter by appending $\mu_k$ as a constant dynamic variable ($
\dot{\mu} = 0$, or in discrete time, $\mu_{k+1} = \mu_k$). Specifically, the library of candidate nonlinear functions $\Theta(X)$ is constructed from polynomial terms in $x_k$ and $\mu_k$ (such as $1, x, \mu, x^2, x\mu, \mu^2, \dots$).

The sparse regression problem is formulated as:
$$X' = \Theta(X) \Xi$$
where $X'$ contains the successor states $x_{k+1}$, $\Theta(X)$ is the matrix evaluated on the state-parameter history, and $\Xi$ contains the sparse coefficient vectors $\xi_k$. Sparse coefficients are determined using sequential thresholded least-squares or LASSO optimization to identify the active terms corresponding to $\mu x$ and $\mu x^2$.

## Build order
1. Simulate the stochastically forced 1D logistic map $x_{k+1} = \mu x_k(1 - x_k) + \eta_k$ across 10 discrete parameter values for $\mu$ with stochastic forcing term $\eta_k$, generating time-series state and parameter snapshots. (Depends on nothing).
2. Construct the library matrix $\Theta(X)$ consisting of polynomial candidate functions of $x$ and $\mu$ up to desired degree (e.g., up to quadratic or cubic terms in $x$ and $\mu$). (Depends on step 1).
3. Set up the regression problem relating the successor state vector $X'$ to the library $\Theta(X)$ via sparse regression (sequential thresholded least-squares). (Depends on step 2).
4. Solve for the coefficient matrix $\Xi$ using sparse regression to isolate active nonlinear and parameterized terms. (Depends on step 3).
5. Extract and output the coefficient of the $\mu x$ term from the recovered coefficient vector corresponding to the logistic map state equation as the candidate result. (Depends on step 4).

## Assumptions
- The stochastic forcing magnitude and the exact set of 10 discrete $\mu$ values sampled for training are assumed to follow standard configurations from the paper's supplemental text (Appendix C), as exact individual seed values and specific grid points are unstated in the main text.