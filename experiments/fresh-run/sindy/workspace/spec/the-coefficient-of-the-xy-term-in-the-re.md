## Equations / algorithm

1. Simulate the chaotic Lorenz system using the governing equations:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial condition $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.

2. Collect time-history data matrices $X$ and $\dot{X}$ from the simulation trajectory, sampled at regular time intervals over a sufficiently long time horizon on the attractor.

3. Construct the candidate library matrix $\Theta(X)$ consisting of polynomial terms up to fifth order in $(x, y, z)$. Specifically, include columns for constant, linear terms ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), cubic, quartic, and quintic polynomial combinations.

4. Formulate the sparse regression problem for each row equation $k$: 
   $$\dot{X}_k = \Theta(X) \xi_k$$
   where $\xi_k$ is the sparse vector of coefficients for the $k$-th state derivative.

5. Solve for the sparse coefficient matrix $\Xi = [\xi_1 \, \xi_2 \, \xi_3]$ using sparse regression (such as sequential thresholded least-squares or LASSO regression) to determine the active nonlinear terms.

## Build order

1. Implement the Lorenz system simulator (dependent on parameters $\sigma, \beta, \rho$ and initial conditions) to generate state snapshots $X$ and derivative snapshots $\dot{X}$. Depends on nothing.
2. Implement the library builder function that constructs the feature matrix $\Theta(X)$ up to fifth-order polynomials given state matrix $X$. Depends on Step 1.
3. Implement the sparse regression solver (sequential thresholded least-squares) to solve $\dot{X} = \Theta(X) \Xi$ for sparse coefficient matrix $\Xi$. Depends on Step 2.
4. Run the complete pipeline (simulation, library construction, sparse regression) and extract the scalar value representing the coefficient of the $xy$ term in the recovered $\dot{y}$ equation, which is the entry corresponding to the $xy$ candidate column in the second column vector ($\xi_2$) of $\Xi$, and write this out as `candidate_result`.

## Assumptions

- It is assumed that the time step $\Delta t$ for numerical integration is set to $0.01$ and integrated using a standard Runge-Kutta scheme (e.g., `ode45` or `RK4`) over a time span of $t \in [0, 100]$, discarding transient initial points if necessary, as exact sampling frequencies and integration tolerances are unstated in the main text.