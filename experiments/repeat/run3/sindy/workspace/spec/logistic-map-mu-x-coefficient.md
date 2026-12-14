## Equations / algorithm

To identify the parameterization of the 1D logistic map with stochastic forcing using SINDy:
1. Consider the stochastically forced logistic map system:
   $$x_{k+1} = \mu x_k (1 - x_k) + \eta_k$$
   which can be expanded as:
   $$x_{k+1} = \mu x_k - \mu x_k^2 + \eta_k$$

2. Collect training data consisting of state measurements $x_k$ sampled across $10$ discrete parameter values of $\mu$ (as indicated in the paper's text and Fig. 3 for the logistic map).

3. Construct the augmented state and parameter vector by appending the constant bifurcation parameter $\mu$ to the dynamics, treating $\mu$ as a state variable with zero time derivative (or step update invariance): $\mu_{k+1} = \mu_k$.

4. Build a library of candidate nonlinear functions $\Theta(X)$ comprising polynomial terms up to appropriate degree (including cross terms between state $x$ and parameter $\mu$, specifically including candidate terms such as $\mu x$ and $\mu x^2$).

5. Formulate the sparse regression problem over the data matrices:
   $$X' = \Theta(X) \Xi$$
   where $X'$ represents the advanced state $x_{k+1}$, $X$ represents the state $x_k$ and parameter $\mu$, and $\Xi$ contains the sparse coefficient vectors.

6. Solve for the sparse coefficients $\xi_k$ using sequential thresholded least-squares or convex $l_1$ minimization (LASSO) to determine the active nonlinear terms.

## Build order

1. Implement the logistic map simulator with stochastic forcing $\eta_k$ to generate state trajectories across $10$ discrete values of the parameter $\mu$ (depends on standard numerical libraries).
2. Construct the library matrix $\Theta(X)$ containing polynomial candidate functions of $x_k$ and $\mu_k$, including the cross-term $\mu x$ and $\mu x^2$ (depends on Step 1).
3. Set up the regression problem relating the successor state $x_{k+1}$ to the library $\Theta(X)$ (depends on Step 2).
4. Apply sparse regression (sequential thresholded least-squares / $l_1$ optimization) to solve for the coefficient matrix $\Xi$ (depends on Step 3).
5. Extract and output the recovered coefficient corresponding to the $\mu x$ term in the identified equation for $x_{k+1}$ (depends on Step 4). The exact scalar to write out as `candidate_result` is the coefficient of the $\mu x$ term in the recovered sparse coefficient vector for the logistic map equation.

## Assumptions

- The 10 discrete parameter values for $\mu$ are sampled uniformly or representatively across the active bifurcation range shown in the paper's bifurcation diagram (e.g., between $\mu = 2.5$ and $\mu = 4.0$).