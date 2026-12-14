## Equations / algorithm
To recover the parameterized logistic map via SINDy, the 1D logistic map with stochastic forcing is defined as:
$$x_{k+1} = \mu x_k (1 - x_k) + \eta_k$$
or equivalently expanded in terms of the candidate features:
$$x_{k+1} = \mu x_k - \mu x_k^2 + \eta_k$$
The expanded right-hand side terms include $\mu x_k$ and $\mu x_k^2$. The objective is to identify the sparse coefficient vector $\Xi$ such that:
$$X_{next} = \Theta(X, \mu) \Xi$$
where $X$ is sampled at $m$ discrete parameter values of $\mu$ (sampled at 10 discrete parameter values as stated in the text), with stochastic forcing $\eta_k$. The library $\Theta(X, \mu)$ includes polynomial terms combining $x_k$ and the parameter $\mu$ (e.g., $\mu x$, $\mu x^2$). The sparse regression problem is solved using sparse regression / sequential thresholded least-squares or $\ell_1$ optimization (LASSO) to determine the coefficient corresponding to the $\mu x$ term.

## Build order
1. Simulate or load stochastically forced 1D logistic map trajectories across 10 discrete parameter values of $\mu$ to generate state measurement data pairs $(x_k, x_{k+1})$ and parameter values $\mu$. Depends on no prior steps.
2. Construct the candidate library matrix $\Theta(X, \mu)$ comprising polynomial terms in $x$ and parameter interactions (specifically including $\mu x$ and $\mu x^2$). Depends on Step 1.
3. Set up and solve the sparse regression problem $X_{next} = \Theta(X, \mu) \Xi$ using sequential thresholded least-squares or $\ell_1$ regularization to find the sparse coefficient matrix $\Xi$. Depends on Step 2.
4. Extract the coefficient of the $\mu x$ term from the recovered sparse coefficient vector $\Xi$, which is written out as the candidate result. Depends on Step 3.

## Assumptions
- The 10 discrete parameter values of $\mu$ used for training data collection span the active dynamical regime of the logistic map uniformly or across its bifurcation cascade.