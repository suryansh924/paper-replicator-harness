## Equations / algorithm
1. Load the state time-series matrix $X$ and derivative matrix $\dot{X}$ from `data.csv`, where columns correspond to state variables $(x, y, z)$ and rows correspond to time samples $t_1, t_2, \dots, t_m$.
2. Construct the library of candidate nonlinear functions $\Theta(X)$ up to fifth-order polynomials in the state variables $(x, y, z)$. The library columns include constant terms, linear terms ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), cubic terms, up to fifth-order polynomial combinations.
3. Solve the sparse regression problem $\dot{X} = \Theta(X)\Xi$ using sequential thresholded least-squares or LASSO (or column-wise sparse least squares) to obtain the coefficient matrix $\Xi = [\xi_1, \xi_2, \xi_3]$. Each column vector $\xi_k$ represents the sparse coefficients for the corresponding row equation $\dot{x}_k = \Theta(x^T)\xi_k$.

## Build order
1. Load `data.csv` into memory to obtain the time-series matrices $X$ and $\dot{X}$, depending on the file format and structure provided by the evaluation harness. Depends on no prior steps.
2. Implement the feature library generator function taking state matrix $X$ and constructing $\Theta(X)$ containing all polynomial terms up to degree 5 in the state variables $(x, y, z)$. Depends on Step 1.
3. Implement the sparse regression solver (sequential thresholded least-squares) to solve $\dot{X} = \Theta(X)\Xi$ for the coefficient matrix $\Xi$. Depends on Step 2.
4. Extract and output the coefficient corresponding to the $y$ term in the recovered $\dot{x}$ equation (the first row equation, corresponding to vector $\xi_1$) as `candidate_result`. Depends on Step 3.

## Assumptions
- The sparse regression threshold parameter and optimization tolerances used in sequential thresholded least-squares are set to standard default values that cleanly isolate active terms from noisy coefficients without explicit hyperparameter tuning mentioned in the main text.