## Equations / algorithm
The 1D logistic map with stochastic forcing is defined as:
\[x_{k+1} = \mu x_k (1 - x_k) + \eta_k\]
which can be expanded into polynomial terms in the state $x_k$ and parameter $\mu$:
\[x_{k+1} = \mu x_k - \mu x_k^2 + \eta_k\]
To identify the dynamics using SINDy for parameterized systems, we append the parameter as a constant state variable whose derivative is zero:
\[\dot{\mu} = 0\]
For discrete-time systems like the logistic map, the SINDy regression framework is set up by constructing data matrices for the state snapshots at time step $k+1$ (acting as the target derivative/next-state matrix $\dot{X}$ or $X'$):%n\[X' = \Theta(X, \mu) \Xi\]%nwhere $X$ is a column vector containing the sampled state measurements $x_k$ across trajectories and parameter values, $\mu$ is the corresponding parameter value column vector, and $\Theta(X, \mu)$ is a library of candidate nonlinear functions (such as polynomials up to a chosen degree, e.g., constants, $x$, $\mu$, $x^2$, $\mu x$, $\mu x^2$, etc.).%n%nSparse coefficients $\Xi$ are determined via sparse regression (such as sequentially thresholded least-squares):%n1. Solve least-squares: $\Xi = \Theta^{\dagger} X'$%n2. Threshold elements of $\Xi$ below a sparsification threshold $\lambda$.%n3. Zero out small coefficients and re-solve least-squares on the active terms until convergence.%n
## Build order
1. Simulate the stochastically forced 1D logistic map across 10 discrete parameter values $\mu$ to generate state trajectories $x_k$ with stochastic forcing $\eta_k$.
2. Construct the data matrix $X'$ (next states $x_{k+1}$) and the state/parameter library matrix $\Theta(X, \mu)$ containing candidate polynomial functions of $x_k$ and $\mu$.
3. Implement the sequential thresholded least-squares sparse regression algorithm (or LASSO) to solve for the coefficient matrix $\Xi$, iterating with thresholding until active terms converge.
4. Extract and output the recovered coefficient corresponding to the $\mu x$ term in the polynomial expansion of the logistic map equation from the resulting coefficient vector $\Xi$.

## Assumptions
- It is assumed that the candidate library $\Theta(X, \mu)$ includes polynomial terms up to at least second order in $x$ and cross-terms with $\mu$ (specifically $\mu x$ and $\mu x^2$), and that the sparsification threshold $\lambda$ in the sequential least-squares routine is tuned appropriately to isolate the correct active terms without eliminating the true dynamics.