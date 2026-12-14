## Equations / algorithm

1. Define the parameterized 1D logistic map with stochastic forcing:
   $$x_{k+1} = \mu x_k (1 - x_k) + \eta_k$$
   which can be expanded into terms including $\mu x_k$ and $\mu x_k^2$.
2. Collect measurements of the state $x$ sampled across 10 discrete parameter values of $\mu$.
3. Construct the candidate library matrix $\Theta(X)$ comprising polynomial terms in $x$ and parameter combinations including $\mu x$ and $\mu x^2$.
4. Set up the sparse regression problem:
   $$\dot{X} = \Theta(X)\Xi$$
   or equivalently for the discrete map update, solving for sparse coefficient vectors $\xi_k$ via sequential thresholded least-squares or $\ell_1$-regularized sparse regression (LASSO).
5. Identify the active terms and extract the resulting coefficient for the $\mu x$ term.

## Build order

1. Implement the stochastic logistic map simulator to generate time-series data across 10 discrete $\mu$ parameter values, depending on specified noise levels and initial conditions.
2. Construct the library builder function that generates candidate nonlinear feature columns (including polynomial powers of $x$ and cross-terms with $\mu$) from the simulated state data matrices, depending on step 1.
3. Implement the sparse regression solver (sequential thresholded least-squares or LASSO regularization) to solve for the coefficient matrix $\Xi$, depending on the data matrices and feature library from step 2.
4. Extract and write out as `candidate_result` the recovered coefficient of the $\mu x$ term in the identified coefficient vector $\Xi$.

## Assumptions

- It is assumed that the discrete parameter values of $\mu$ span the range necessary to capture the bifurcation cascade as shown in the paper's figures, and that the specific noise realization $\eta_k$ follows a standard zero-mean Gaussian distribution with a magnitude consistent with the paper's stochastic forcing setup.