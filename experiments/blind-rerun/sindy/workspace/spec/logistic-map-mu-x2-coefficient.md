## Equations / algorithm
1. Consider the 1D logistic map with stochastic forcing:
   $x_{k+1} = \mu x_k (1 - x_k) + \eta_k$
   which expands to the polynomial terms in state and parameter:
   $x_{k+1} = \mu x_k - \mu x_k^2 + \eta_k$.
2. Collect training data consisting of time series measurements of $x_k$ sampled at $m$ discrete parameter values of $\mu$ (sampled at 10 discrete parameter values as stated in the text).
3. Construct the library of candidate nonlinear functions $\Theta(X)$ comprising polynomial terms up to appropriate degree in $x$ and parameter $\mu$ (e.g., constant, $\mu$, $x$, $x^2$, $\mu x$, $\mu x^2$, etc.).
4. Set up the sparse regression problem to find the sparse coefficient matrix $\Xi$ such that $X' = \Theta(X) \Xi$, where $X'$ represents the advanced state $x_{k+1}$ or equivalent discrete-time stepping.
5. Solve the sparse regression problem using sequential thresholded least-squares or LASSO ($\ell_1$-regularized regression) to determine active terms and their coefficients.

## Build order
1. Implement the stochastic logistic map simulation to generate state trajectories across the 10 discrete parameter values of $\mu$ with stochastic forcing noise $\eta_k$.
2. Build the candidate library builder function that constructs $\Theta(X)$ containing polynomial combinations of $x_k$ and parameter $\mu$.
3. Implement the sparse regression solver (sequential thresholded least-squares) to estimate coefficient matrix $\Xi$ mapping $\Theta(X)$ to the next-step states $x_{k+1}$.
4. Execute the identification pipeline on the simulated dataset and extract the recovered coefficient corresponding to the $\mu x^2$ term (which represents the coefficient of the $\mu x^2$ term in the recovered logistic map equation).

## Assumptions
- The specific noise magnitude distribution for $\eta_k$ and the exact set of 10 discrete $\mu$ values are not exhaustively enumerated in the main text body (referred to SI Appendix, Appendix C), so standard representative ranges spanning the bifurcation regime of the logistic map are assumed.
- Sequential thresholded least-squares threshold parameter $\lambda$ is assumed to be tuned to a standard operating value that isolates the correct parsimonious terms.