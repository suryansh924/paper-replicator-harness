## Equations / algorithm
The Lorenz system is defined by the equations of motion:
$$\dot{x} = \sigma(y - x)$$
$$\dot{y} = x(\rho - z) - y$$
$$\dot{z} = xy - \beta z$$
with parameter values $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial conditions $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$. Data matrices $X$ and $\dot{X}$ are constructed from state snapshots and time derivatives over time $t_1, t_2, \dots, t_m$.

A library of candidate nonlinear functions $\Theta(X)$ is constructed using polynomials up to fifth order in $(x, y, z)$:
$$\Theta(X) = \begin{bmatrix} x(t) & y(t) & z(t) & x(t)^2 & x(t)y(t) & \dots & z(t)^5 \end{bmatrix}$$

The sparse coefficients $\Xi = [\xi_1 \xi_2 \dots \xi_n]$ are determined by solving the overdetermined regression problem via sequential thresholded least-squares or convex $l_1$ minimization:
$$\dot{X} = \Theta(X)\Xi$$

## Build order
1. Simulate the Lorenz system starting from $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$ using a numerical ODE solver (e.g., explicit Runge-Kutta) with parameter values $\sigma = 10$, $\beta = 8/3$, and $\rho = 28$ to generate time-series state data $X$ and derivative data $\dot{X}$. Depends on nothing.
2. Construct the library matrix $\Theta(X)$ up to fifth-order polynomial terms in $x$, $y$, and $z$ from the state data $X$. Depends on Step 1.
3. Solve the sparse regression problem $\dot{X} = \Theta(X)\Xi$ using sequential thresholded least-squares to obtain the coefficient matrix $\Xi$. Depends on Steps 1 and 2.
4. Extract and write out the coefficient of the $x$ term in the recovered $\dot{y}$ equation (corresponding to the parameter $\rho$) from the second column of the sparse coefficient matrix $\Xi$, specifically the coefficient associated with the linear or relevant cross-term matching the $\rho x$ dynamics. Depends on Step 3.

## Assumptions
- It is assumed that the time-stepping for the Lorenz system simulation uses a standard adaptive Runge-Kutta scheme (e.g., `ode45`) with a time span from $t = 0$ to $t = 20$ with a time step of $\Delta t = 0.01$ (or equivalent high-resolution adaptive steps), as standard for generating attractor trajectories.