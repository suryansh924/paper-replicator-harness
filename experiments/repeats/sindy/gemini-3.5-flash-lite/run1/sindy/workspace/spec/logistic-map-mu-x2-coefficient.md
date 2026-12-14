## Equations / algorithm
The 1D logistic map with stochastic forcing is defined as:

$$x_{k+1} = \mu x_k (1 - x_k) + \eta_k$$

To identify the governing equation using sparse regression (SINDy) with a bifurcation parameter $\mu$, the system is augmented by appending the trivial parameter dynamics:

$$\dot{\mu} = 0$$

For discrete maps, the state update is expressed in matrix form analogously to continuous systems:

$$X' = \Theta(X, \mu) \Xi$$

where $X$ is the data matrix of states and parameters, $X'$ is the advanced state matrix ($x_{k+1}$), and $\Theta(X, \mu)$ is a library of candidate nonlinear functions of $x$ and $\mu$ up to appropriate polynomial degrees (including terms such as $1, x, \mu, x^2, \mu x, \mu x^2$, etc.). The sparse coefficient matrix $\Xi$ is determined via sequential thresholded least-squares or sparse regression, solving min-norm or $\ell_1$-regularized subproblems for each row to identify the active terms and their coefficients.

## Build order
1. Simulate or load time-series trajectories of the stochastically forced logistic map across the specified discrete parameter values $\mu$ (sampled at 10 discrete parameter values as reported in the paper).
2. Construct the data matrices $X$ (containing states $x_k$ and parameters $\mu$) and $X'$ (containing advanced states $x_{k+1}$).
3. Build the candidate library matrix $\Theta(X, \mu)$ incorporating polynomial functions of $x_k$ and the parameter $\mu$ up to the chosen maximum degree.
4. Perform sparse regression (using sequential thresholded least-squares) to solve $X' = \Theta(X, \mu) \Xi$ for the sparse coefficient matrix $\Xi$.
5. Extract and output the coefficient corresponding specifically to the $\mu x^2$ term (or equivalent parameter-state interaction term representing $\mu x_k^2$ or expanded $\mu x_k - \mu x_k^2$) in the recovered equation for the logistic map dynamics as the scalar `candidate_result`.

## Assumptions
- It is assumed that the candidate library $\Theta(X, \mu)$ includes polynomial terms up to quadratic or cubic order in $x$ multiplied by $\mu$ (e.g., $\mu x$ and $\mu x^2$) to properly capture the expansion of $\mu x_k (1 - x_k) = \mu x_k - \mu x_k^2$.
- It is assumed that the sparse regression threshold parameter is tuned appropriately (standard practice in SINDy implementation) to recover the exact parsimonious terms without retaining spurious noise terms.