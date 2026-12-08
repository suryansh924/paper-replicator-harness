## Equations / algorithm

1. Consider the stochastically forced 1D logistic map parameterized by $\mu$:
   $$x_{k+1} = \mu x_k(1 - x_k) + \eta_k$$
   where $\eta_k$ represents stochastic forcing/noise.
2. Extend the dynamics to include the parameter $\mu$ as an augmented state with zero dynamics:
   $$\dot{x} = f(x; \mu)$$
   $$\dot{\mu} = 0$$
   For discrete maps, the state update formulation is framed in the SINDy sparse regression framework by stacking measurements across 10 discrete parameter values of $\mu$.
3. Construct the library of candidate nonlinear functions $\Theta(X)$ consisting of polynomial terms up to appropriate degree (including cross-terms like $\mu x$ and $\mu x^2$).
4. Solve the sparse regression problem via sequential thresholded least-squares or convex optimization to determine the sparse coefficient vector $\Xi$:
   $$X' = \Theta(X)\Xi$$
   where $X'$ represents the advanced state values or time derivatives.

## Build order

1. **Data Generation**: Simulate the 1D logistic map with stochastic forcing across 10 discrete parameter values of $\mu$ to generate state history matrices $X$ and $X'$. Depends on no prior modules.
2. **Library Construction**: Build the candidate function library matrix $\Theta(X)$ incorporating polynomial combinations of the state $x$ and parameter $\mu$. Depends on step 1.
3. **Sparse Regression Solver**: Implement sequential thresholded least-squares (or $\ell_1$ optimization) to solve for the sparse coefficient matrix $\Xi$. Depends on step 2.
4. **Parameter Extraction**: Extract the identified coefficient corresponding to the $\mu x$ (or $\mu x(1-x)$) term from the solved coefficient vector. This specific scalar value—the recovered $\mu$ coefficient in the identified logistic map dynamics—is written out as `candidate_result`.

## Assumptions

- The 10 discrete parameter values of $\mu$ used for training data collection span the bifurcation cascade of interest uniformly within the range tested in the paper.