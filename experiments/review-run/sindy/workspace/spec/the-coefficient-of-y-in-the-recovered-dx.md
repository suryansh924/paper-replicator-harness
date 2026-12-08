## Equations / algorithm
The Lorenz system is defined by the equations of motion:
$$\dot{x} = \sigma(y - x)$$
$$\dot{y} = x(\rho - z) - y$$
$$\dot{z} = xy - \beta z$$

Parameters are set to $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, with initial conditions $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$. Data matrices $X$ and $\dot{X}$ are constructed by collecting state snapshots and their time derivatives. A library of candidate nonlinear functions $\Theta(X)$ is constructed using polynomials up to fifth order in $(x, y, z)$:
$$\Theta(X) = \begin{bmatrix} x(t) & y(t) & z(t) & x(t)^2 & x(t)y(t) & \cdots & z(t)^5 \end{bmatrix}$$

The sparse coefficient matrix $\Xi = \begin{bmatrix} \xi_1 & \xi_2 & \xi_3 \end{bmatrix}$ is determined by solving the sparse regression problem via sequential thresholded least-squares or $\ell_1$ minimization (LASSO) corresponding to:
$$\dot{X} = \Theta(X)\Xi$$
where each column $\xi_k$ represents the sparse vector of coefficients for the $k$-th row equation $\dot{x}_k = f_k(x) = \Theta(x^T)\xi_k$.

## Build order
1. Simulate the true Lorenz system forward in time using an adaptive step size ODE solver with parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial condition $(-8, 7, 27)^T$ over a specified time window to generate state data $X$ and derivative data $\dot{X}$. Depends on: nothing.
2. Construct the library matrix $\Theta(X)$ evaluating polynomial terms up to fifth order from the columns of state matrix $X$. Depends on: Step 1.
3. Perform sparse regression (via sequential thresholded least-squares) on each column of $\dot{X}$ using the library $\Theta(X)$ to obtain the coefficient matrix $\Xi$. Depends on: Step 2.
4. Extract and output the coefficient value corresponding to the $y$ term in the recovered $\dot{x}$ equation (specifically, the entry for the $(y)$ candidate function in the sparse coefficient vector $\xi_1$). Depends on: Step 3.

## Assumptions
- The time-stepping integration scheme used to generate the Lorenz trajectory uses a standard adaptive Runge-Kutta method (e.g., `ode45`) with default relative and absolute tolerances of $10^{-6}$.