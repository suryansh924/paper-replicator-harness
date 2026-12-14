## Equations / algorithm

1. Consider the stochastically forced 1D logistic map system augmented with a constant parameter state $\mu$:
   $$x_{k+1} = \mu x_k (1 - x_k) + \eta_k$$
   $$\mu_{k+1} = \mu_k$$
   where $\eta_k$ represents stochastic forcing.

2. Collect training measurements across $m$ total snapshots spanning $10$ discrete parameter values of $\mu$. Assemble the state matrix $X$ and the time-advanced state matrix $X'$ (representing the left-hand side or next-step states) such that:
   $$X' = \Theta(X) \Xi + Z$$
   where $\Theta(X)$ is a library of candidate nonlinear functions of $x$ and $\mu$ (including polynomial terms up to appropriate degree, specifically containing terms like $\mu x$ and $\mu x^2$), and $Z$ represents noise.

3. Perform sparse regression (either via sequential thresholded least-squares or LASSO $\ell_1$-regularization) to solve for the sparse coefficient matrix $\Xi$, which determines the active terms in the governing update equations.

4. Extract the specific coefficient corresponding to the $\mu x^2$ term in the equation governing $x_{k+1}$ from the identified sparse coefficient vector.

## Build order

1. **Simulator and Data Generation**: Implement the simulation of the 1D logistic map with stochastic forcing across 10 discrete parameter values of $\mu$ to generate time-series state measurements $X$ and next-step states $X'$. Depends on no prior steps.
2. **Library Construction**: Build the candidate function library $\Theta(X)$ containing polynomial terms in $x$ and parameter $\mu$ up to the required degree. Depends on Step 1.
3. **Sparse Regression Solver**: Implement the sparse regression optimization routine (sequential thresholded least-squares or $\ell_1$ regularized regression) to solve $X' = \Theta(X)\Xi$. Depends on Step 2.
4. **Coefficient Extraction**: Write out the scalar value representing the coefficient of the $\mu x^2$ term in the recovered logistic map equation from the columns of $\Xi$. Depends on Step 3.

## Assumptions

- The precise polynomial library degrees, exact thresholding parameters for sequential least-squares, and exact noise magnitude/seed for stochastic forcing are assumed based on standard implementations referenced in the paper's companion code repository.