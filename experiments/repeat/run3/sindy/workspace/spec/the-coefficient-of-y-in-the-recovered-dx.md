## Equations / algorithm
1. **Lorenz System Simulation**: Simulate the canonical chaotic Lorenz system using the equations:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameters $\sigma = 10$, $\rho = 28$, $\beta = 8/3$, and initial conditions $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.
   Generate state history $X$ and derivative history $\dot{X}$ sampled at multiple time steps $t_1, t_2, \dots, t_m$.
2. **Library Construction**: Construct the candidate nonlinear library $\Theta(X)$ consisting of polynomial terms up to fifth order in $(x, y, z)$:
   $$\Theta(X) = \begin{bmatrix} x(t) & y(t) & z(t) & x(t)^2 & x(t)y(t) & \dots & z(t)^5 \end{bmatrix}$$
3. **Sparse Regression (SINDy)**: Solve the sparse regression problem for the coefficient matrix $\Xi = [\xi_1 \, \xi_2 \, \xi_3]$ using sequential thresholded least-squares or convex $\ell_1$ minimization (LASSO) to satisfy:
   $$\dot{X} = \Theta(X)\Xi$$
   where each column $\xi_k$ represents the sparse coefficient vector for the $k$-th row equation $\dot{x}_k = f_k(x) = \Theta(x^T) \xi_k$.

## Build order
1. Implement the Lorenz system numerical integrator (e.g., using `scipy.integrate.solve_ivp` with high tolerance) using the specified parameters and initial conditions to produce state time-series data $X$ and analytic/numeric derivative data $\dot{X}$. Depends on step 0 (none).
2. Construct the library builder function that takes state matrix $X$ and generates the complete polynomial library matrix $\Theta(X)$ up to fifth order. Depends on step 1.
3. Implement the sparse regression solver (sequential thresholded least-squares or LASSO) to solve $\dot{X} = \Theta(X)\Xi$ for the coefficient matrix $\Xi$. Depends on step 2.
4. Extract and write out the target scalar: the coefficient of the $y$ term (or corresponding library column for $(y - x)$ expansion, specifically the linear coefficient multiplying $y$ in the first row equation $\dot{x}$) in the recovered $\Xi$ matrix as `candidate_result`. Depends on step 3.

## Assumptions
- The time span for the simulation is assumed to be $t \in [0, 20]$ with a time step $\Delta t = 0.01$, and data sampling is dense enough to capture the attractor dynamics accurately.