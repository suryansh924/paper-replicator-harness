## Equations / algorithm
The Lorenz system is defined by the governing differential equations:
$$\dot{x} = \sigma(y - x)$$
$$\dot{y} = x(\rho - z) - y$$
$$\dot{z} = xy - \beta z$$
with standard parameters $\sigma = 10$, $\beta = 8/3$, and $\rho = 28$. Trajectories are generated starting from initial condition $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$ by integrating the system over a time span (e.g., $t \in [0, 20]$ with a fine time step using an adaptive ODE solver such as `ode45`).

The Sparse Identification of Nonlinear Dynamics (SINDy) algorithm proceeds as follows:
1. Construct data matrices $X$ and $\dot{X}$ from the time-series snapshots and their time derivatives.
2. Build a library of candidate nonlinear functions $\Theta(X)$ consisting of polynomials up to fifth order in $(x, y, z)$, specifically including constant, linear, quadratic ($x^2, xy, y^2$, etc.), cubic, quartic, and quintic terms.
3. Solve the sparse regression problem $\dot{X} = \Theta(X)\Xi$ column by column using sequential thresholded least-squares or convex $l_1$ minimization (LASSO) to determine the sparse coefficient matrix $\Xi = [\xi_1, \xi_2, \xi_3]$.
4. Specifically, for the third row equation corresponding to $\dot{z}$, identify the coefficient vector $\xi_3$ associated with the library $\Theta(X)$, where the candidate terms include the $xy$ feature.

## Build order
1. Implement the Lorenz system simulator taking parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial condition $(-8, 7, 27)^T$ to produce state trajectories and exact time derivatives $\dot{X}$. Depends on nothing.
2. Implement the library builder function that takes state data matrix $X$ and constructs the matrix $\Theta(X)$ containing polynomial terms up to fifth order in $(x, y, z)$. Depends on step 1.
3. Implement the sparse regression solver (sequential thresholded least-squares or LASSO) to solve $\dot{X} = \Theta(X)\Xi$ for the coefficient matrix $\Xi$. Depends on step 2.
4. Extract and write out the coefficient of the xy term in the recovered dz/dt equation from the third column vector $\xi_3$ of the identified coefficient matrix $\Xi$.

## Assumptions
- The integration time span is set to $t \in [0, 20]$ with a time step of $\Delta t = 0.01$ using a standard Runge-Kutta integrator (`ode45`), which is standard for generating sufficient attractor coverage for the Lorenz system.