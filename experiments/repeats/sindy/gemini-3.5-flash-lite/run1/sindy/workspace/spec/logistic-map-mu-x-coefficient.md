## Equations / algorithm

To identify the parameterization of the 1D logistic map with stochastic forcing using SINDy:
1. The underlying true dynamical system is defined as:
   $$x_{k+1} = \mu_k x_k (1 - x_k) + \eta_k$$
   which expands to:
   $$x_{k+1} = \mu_k x_k - \mu_k x_k^2 + \eta_k$$
   where $x_k$ is the state and $\mu_k$ is the bifurcation parameter sampled at 10 discrete parameter values.
2. Construct the data matrices $X'$ (representing the next-state values $x_{k+1}$) and the state/parameter feature library matrix $\Theta(X, \mu)$ containing candidate nonlinear functions of $x_k$ and $\mu_k$ (such as constant, $x$, $\mu$, $x^2$, $\mu x$, $\mu x^2$, etc., up to appropriate polynomial orders).
3. Set up the sparse regression problem:
   $$X' = \Theta(X, \mu) \Xi$$
   where $\Xi$ is the matrix of sparse coefficient vectors.
4. Solve each column of $\Xi$ using sparse regression (such as sequential thresholded least-squares or LASSO) to determine the active terms governing the parameterized dynamics.

## Build order

1. Simulate or generate the 1D logistic map time-series data across 10 discrete parameter values of $\mu$ with stochastic forcing $\eta_k$, yielding state trajectories $x_k$ and successor states $x_{k+1}$. (Depends on nothing).
2. Construct the library matrix $\Theta(X, \mu)$ containing polynomial candidate functions of the state $x$ and parameter $\mu$. (Depends on Step 1).
3. Solve the sparse regression problem $X' = \Theta(X, \mu) \Xi$ to obtain the sparse coefficient matrix $\Xi$. (Depends on Step 2).
4. Extract and output the coefficient corresponding specifically to the $\mu x$ term in the recovered equation for $x_{k+1}$ from the sparse coefficient matrix $\Xi$ as `candidate_result`. (Depends on Step 3).

## Assumptions

- It is assumed that the candidate library $\Theta(X, \mu)$ explicitly includes the term $\mu x$ (or $\mu x_k$) along with other polynomial terms up to quadratic or cubic order in $x$ and $\mu$, which is standard for recovering parameterized normal forms.