## Equations / algorithm

1. Simulate the chaotic Lorenz system using the governing equations:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial condition $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.
2. Collect time-history data matrices $X$ and $\dot{X}$ over a sufficient time interval and sampling rate $m$. Each row of $X$ is a state snapshot $(x(t_i), y(t_i), z(t_i))$, and each row of $\dot{X}$ is the time derivative snapshot.
3. Construct a library of candidate nonlinear functions $\Theta(X)$ comprising polynomials in $(x, y, z)$ up to fifth order:
   $$\Theta(X) = \begin{bmatrix} x(t) & y(t) & z(t) & x(t)^2 & x(t)y(t) & \cdots & z(t)^5 \end{bmatrix}$$
4. Solve the sparse regression problem $\dot{X} = \Theta(X)\Xi$ via sparse regression (such as sequential thresholded least-squares or LASSO) to determine the sparse coefficient matrix $\Xi = \begin{bmatrix} \xi_1 & \xi_2 & \xi_3 \end{bmatrix}$. Each column vector $\xi_k$ corresponds to the coefficients for the right-hand side of row equation $\dot{x}_k$.

## Build order

1. Implement the Lorenz system simulator using the explicit parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial conditions $(-8, 7, 27)^T$, depending on a numerical ordinary differential equation solver.
2. Construct the time-series data collection pipeline that generates state matrices $X$ and derivative matrices $\dot{X}$, depending on step 1.
3. Implement the library builder that constructs the candidate feature matrix $\Theta(X)$ up to fifth-order polynomials in $(x, y, z)$, depending on step 2.
4. Implement the sparse regression solver (sequential thresholded least-squares or LASSO) to solve $\dot{X} = \Theta(X)\Xi$ for the coefficient matrix $\Xi$, depending on step 3.
5. Extract and output as `candidate_result` the scalar value corresponding to the coefficient of the $z$ term (i.e., the coefficient of the $z$ candidate function column) in the recovered $\dot{z}$ equation vector $\xi_3$, which represents $-\beta$.

## Assumptions

- The simulation time span, integration time step (e.g., adaptive time step via standard ODE solvers like `ode45`), total number of sample snapshots $m$, and specific sparsity threshold/tolerance parameters in the sparse regression optimization routine are set to standard defaults sufficient to recover the coefficients to high precision as implied by the paper's stable attractor reconstruction.