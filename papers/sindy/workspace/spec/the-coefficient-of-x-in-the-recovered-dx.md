## Equations / algorithm
1. Generate trajectory data for the Lorenz system:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with canonical parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial conditions $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.
2. Construct the candidate library matrix $\Theta(X)$ containing polynomial terms up to fifth order in $(x, y, z)$:
   $$\Theta(X) = \begin{bmatrix} x(t) & y(t) & z(t) & x(t)^2 & x(t)y(t) & \cdots & z(t)^5 \end{bmatrix}$|
3. Formulate the sparse regression problem to find coefficient vectors $\Xi = [\xi_1 \; \xi_2 \; \xi_3]$:
   $$\dot{X} = \Theta(X)\Xi$$
4. Solve each column regression problem using sequential thresholded least-squares or LASSO to identify the sparse coefficient vector $\xi_1$ corresponding to $\dot{x} = \Theta(x^T)\xi_1$, specifically verifying that the coefficient of the $x$ term matches $-10.0$ within the $0.03\%$ relative accuracy tolerance.

## Build order
1. Implement the Lorenz system ODE integrator using the specified parameters and initial conditions to generate state time-series matrix $X$ and derivative matrix $\dot{X}$. (Depends on: none)
2. Construct the polynomial feature library $\Theta(X)$ up to fifth order given state matrix $X$. (Depends on: step 1)
3. Implement the sparse regression solver (sequential thresholded least-squares) to solve $\dot{X} = \Theta(X)\Xi$. (Depends on: step 2)
4. Extract the coefficient of $x$ from the first row equation ($\dot{x}$) and verify it meets the $-10.0$ target within $0.03\%$. (Depends on: step 3)

## Assumptions
- The integration time span, number of sample points $m$, and integration time step $\Delta t$ are chosen sufficiently dense (e.g., standard RK4 with $\Delta t = 0.01$ over several hundred time units) to ensure regression stability and accuracy.