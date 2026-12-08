## Equations / algorithm

1. Simulate the Lorenz system governed by:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial conditions $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.
2. Collect time-history data of the states $x(t)$, $y(t)$, $z(t)$ and time derivatives $\dot{x}(t)$, $\dot{y}(t)$, $\dot{z}(t)$ sampled over time interval $t \in [0, 10]$ with a time step of $\Delta t = 0.01$, resulting in data matrices $X$ and $\dot{X}$.
3. Construct a library of candidate nonlinear functions $\Theta(X)$ comprising polynomial terms up to fifth order in $(x, y, z)$ (constant, linear, quadratic, cubic, quartic, and quintic terms).
4. Solve the sparse regression problem via sequential thresholded least-squares (or $\ell_1$-regularized optimization) to determine the sparse coefficient matrix $\Xi = [\xi_1, \xi_2, \xi_3]$ satisfying $\dot{X} = \Theta(X)\Xi$.
5. Extract the coefficient corresponding to the $x$ term in the first column vector $\xi_1$ (associated with the governing equation for $\dot{x}$). Note that the true equation for $\dot{x}$ is $\dot{x} = -\sigma x + \sigma y$, so this coefficient corresponds to $-\sigma$.

## Build order

1. Implement the Lorenz system numerical integrator using an ODE solver (e.g., `scipy.integrate.solve_ivp` with `RK45`) using the specified parameters and initial conditions.
2. Implement data matrix collection for $X$ and $\dot{X}$ over the designated time span and sampling rate.
3. Implement the feature library generator function $\Theta(X)$ up to fifth-order polynomials for three state variables.
4. Implement the sparse regression solver (sequential thresholded least-squares) to solve $\dot{X} = \Theta(X)\Xi$.
5. Extract and output as `candidate_result` the numerical value of the coefficient of the $x$ term in the first column vector $\xi_1$ of the recovered sparse coefficient matrix $\Xi$.

## Assumptions

- The integration time span is assumed to be $t \in [0, 10]$ with step size $\Delta t = 0.01$ to provide sufficient snapshot samples on the attractor for accurate sparse regression.