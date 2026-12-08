## Equations / algorithm

1. Simulate the Lorenz system governed by:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial condition $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.
2. Collect time-history data over a time span $t \in [0, 20]$ with a time step of $\Delta t = 0.01$, using an adaptive ode solver (e.g., `scipy.integrate.solve_ivp` with `method='RK45'`).
3. Construct the state matrix $X$ and derivative matrix $\dot{X}$ of shape $m \times 3$, where $m$ is the number of time samples.
4. Build the candidate library $\Theta(X)$ consisting of polynomial terms up to fifth order in $(x, y, z)$: constant, linear, quadratic ($x^2, xy, y^2, yz, xz, z^2$), cubic, quartic, and quintic terms.
5. Perform sparse regression to solve $\dot{X} = \Theta(X) \Xi$ for the coefficient matrix $\Xi$, column by column, using sequential thresholded least-squares (sparsifying threshold $\lambda = 0.1$). Specifically, solve least-squares for all coefficients, set coefficients smaller than $\lambda$ to zero, and repeat least-squares on the remaining non-zero columns until support converges.

## Build order

1. Implement the Lorenz system ODE RHS and numerical simulation to generate $X$ and $\dot{X}$ matrices (depends on parameters and initial conditions).
2. Implement the library builder function that constructs polynomial feature matrix $\Theta(X)$ up to fifth order from state data $X$ (depends on step 1).
3. Implement the sequential thresholded least-squares sparse regression solver to identify coefficient matrix $\Xi$ (depends on step 2).
4. Extract and output the numerical value of the coefficient corresponding to the $xy$ term in the third row equation ($\dot{z}$ equation) from the recovered coefficient matrix $\Xi$ as `candidate_result` (depends on step 3).

## Assumptions

- The integration time span is set to $t \in [0, 20]$ with step size $\Delta t = 0.01$, yielding 2001 time samples, which is sufficient to capture the chaotic attractor dynamics for training.
- The sequential thresholded least-squares sparsifying threshold is set to $\lambda = 0.1$, which cleanly separates active and inactive terms in the sparse regression for the Lorenz system library.