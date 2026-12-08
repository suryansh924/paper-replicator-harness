## Equations / algorithm
1. Simulate the Lorenz system governed by the equations:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial condition $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.
2. Collect time-series data $x(t)$, $y(t)$, $z(t)$ and time derivative data $\dot{x}(t)$, $\dot{y}(t)$, $\dot{z}(t)$ sampled at time steps $\Delta t$ over a specified time horizon (e.g., $t \in [0, 25]$ with $\dt = 0.01$).
3. Construct the data matrices $X$ and $\dot{X}$ where each row corresponds to a temporal snapshot of the state vector $(x, y, z)$ and its derivative $(\dot{x}, \dot{y}, \dot{z})$ respectively.
4. Build a library of candidate nonlinear functions $\Theta(X)$ consisting of polynomials up to fifth degree in the variables $x, y, z$: constant, linear terms ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), up to fifth-order polynomial terms.
5. Solve the sparse regression problem via sequential thresholded least-squares or convex $L_1$ minimization to determine the sparse coefficient matrix $\Xi = [\xi_1 \; \xi_2 \; \xi_3]$ satisfying:
   $$\dot{X} = \Theta(X)\Xi$$
   where each column $\xi_k$ represents the coefficients for the row equation $\dot{x}_k = f_k(x) = \Theta(x^T)\xi_k$.

## Build order
1. Implement the Lorenz system numerical simulator using an ODE solver (e.g., `scipy.integrate.solve_ivp` with default tolerances or fixed-step Runge-Kutta) using the exact parameters $\sigma=10$, $\beta=8/3$, $\rho=28$, and initial conditions $(-8, 7, 27)^T$. Depends on nothing.
2. Construct the data matrices $X$ and $\dot{X}$ from the simulated trajectory. Depends on step 1.
3. Implement the library generator function to construct the polynomial feature library $\Theta(X)$ up to fifth order for the state variables $x, y, z$. Depends on step 2.
4. Implement the sparse regression solver (sequential thresholded least-squares or LASSO) to solve for the coefficient matrix $\Xi$ mapping $\Theta(X)$ to $\dot{X}$. Depends on step 3.
5. Extract and output the specific scalar coefficient value: the coefficient of the $y$ term in the recovered $\dot{y}$ equation, corresponding to the entry for the linear $y$ feature in the second column vector $\xi_2$.

## Assumptions
- The sequential thresholded least-squares sparsification threshold is assumed to be set to a value (e.g., $0.04$ or tuned within a standard range) that correctly yields the sparse coefficient vector without eliminating active terms or retaining spurious ones.