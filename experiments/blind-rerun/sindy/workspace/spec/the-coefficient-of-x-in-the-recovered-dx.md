## Equations / algorithm

1. **Lorenz System Simulation**: Simulate the canonical Lorenz system given by:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial conditions $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$. Integrate over time using a suitable adaptive time-stepping ODE solver to generate trajectory data.

2. **Data Matrix Construction**: Collect time-series snapshots of the state vector $x(t) = [x(t), y(t), z(t)]^T$ and its time derivative $\dot{x}(t)$ sampled at times $t_1, t_2, \dots, t_m$. Form matrices $X$ and $\dot{X}$ of size $m \times 3$, where each row contains a state snapshot or its derivative.

3. **Library Construction**: Construct a library of candidate nonlinear functions $\Theta(X)$ comprising polynomial terms up to fifth order in $(x, y, z)$. Specifically, $\Theta(X)$ includes constant, linear ($x, y, z$), quadratic ($x^2, xy, xz, y^2, yz, z^2$), cubic, quartic, and quintic polynomial terms.

4. **Sparse Regression (SINDy)**: Solve the sparse regression problem for the coefficient matrix $\Xi = [\xi_1, \xi_2, \xi_3]$ in:
   $$\dot{X} = \Theta(X)\Xi$$
   using sequential thresholded least-squares or convex $\ell_1$ minimization (LASSO) to determine the sparse vectors of coefficients $\xi_k$ for each row equation $\dot{x}_k = f_k(x) = \Theta(x^T)\xi_k$.

## Build order

1. Implement the Lorenz system ODE RHS function using the specified parameters ($\sigma = 10$, $\beta = 8/3$, $\rho = 28$) and initial conditions $(-8, 7, 27)^T$.
2. Implement a time-stepping simulation loop to generate matrices $X$ and $\dot{X}$ from the Lorenz system trajectory.
3. Build the polynomial feature library generator $\Theta(X)$ up to fifth order for a given state matrix $X$, depending on step 2.
4. Implement the sparse regression solver (sequential thresholded least-squares or $\ell_1$ optimization) to solve $\dot{X} = \Theta(X)\Xi$, depending on step 3.
5. Extract and output the scalar value representing the coefficient of the $y$ term in the first row equation ($\dot{x}$ equation), corresponding to the coefficient of $y$ in $\xi_1$ (which represents $-\sigma$).

## Assumptions

- The integration time span, number of sample points $m$, and time step $\Delta t$ for the Lorenz trajectory simulation follow standard defaults adequate for reproducing attractor dynamics (e.g., integrating up to $t=20$ or $t=30$ with a time step of $0.01$ or adaptive stepping).
- The thresholding parameter in the sequential thresholded least-squares algorithm is tuned appropriately (e.g., via cross-validation or a small threshold like $0.1$) to correctly identify the sparse nonzero coefficients without eliminating true terms.