## Equations / algorithm

1. Simulate the Lorenz system governed by:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial condition $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.
2. Collect state measurements $X$ and derivatives $\dot{X}$ over time, sampled at a time step $\Delta t = 0.01$ for a total time duration of $t \in [0, 20]$.
3. Construct the candidate library $\Theta(X)$ consisting of polynomial terms up to fifth order in $(x, y, z)$:
   $$\Theta(X) = \begin{bmatrix} x & y & z & x^2 & xy & \dots & z^5 \end{bmatrix}$$
4. Formulate the sparse regression problem to find the coefficient matrix $\Xi = \begin{bmatrix} \xi_1 & \xi_2 & \xi_3 \end{bmatrix}$ such that:
   $$\dot{X} = \Theta(X)\Xi$$
5. Solve for each sparse coefficient vector $\xi_k$ (for $k = 1, 2, 3$) using sequential thresholded least-squares or sparse regression ($\ell_1$ regularization / LASSO) to determine the active terms in the right-hand side dynamics.

## Build order

1. Implement the Lorenz system ODE simulator using a numerical integrator (e.g., `scipy.integrate.solve_ivp` or `odeint`) with parameters $\sigma=10, \beta=8/3, \rho=28$ and initial conditions $(-8, 7, 27)^T$ over $t \in [0, 20]$ with step size $\Delta t = 0.01$.
2. Construct the time-series state matrix $X$ and compute the exact or numerically approximated time derivative matrix $\dot{X}$. Depends on step 1.
3. Build the library generator function that takes $X$ and computes polynomial feature columns up to fifth order in $x, y, z$. Depends on step 2.
4. Implement the sparse regression solver (sequential thresholded least-squares or LASSO) to solve $\dot{X} = \Theta(X)\Xi$ for the coefficient matrix $\Xi$. Depends on step 3.
5. Extract and output the scalar value corresponding to the coefficient of the $z$ term in the recovered $\dot{z}$ equation, which is the third element of the third column vector $\xi_3$ corresponding to the feature matching $z$ (or $-z$) in the $\dot{z}$ row equation (specifically, the coefficient of $z$ in $\dot{z}$, equal to $-\beta$). Depends on step 4.

## Assumptions

- The integration time span is assumed to be $t \in [0, 20]$ with a uniform time step $\Delta t = 0.01$ to generate sufficient trajectory snapshots for accurate sparse regression.