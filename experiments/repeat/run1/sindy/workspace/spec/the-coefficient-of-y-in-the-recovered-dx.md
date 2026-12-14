## Equations / algorithm
1. **Lorenz System Simulation**: Simulate the canonical chaotic Lorenz system defined by the differential equations:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   using canonical parameter values $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial condition $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.
2. **Data Collection**: Sample the state trajectory over time to form the data matrix $X$ and compute or measure the time derivative matrix $\dot{X}$. Each row of $X$ and $\dot{X}$ corresponds to a time snapshot.
3. **Library Construction**: Construct the candidate nonlinear library matrix $\Theta(X)$ consisting of polynomial functions up to fifth order in $(x, y, z)$:
   $$\Theta(X) = \begin{bmatrix} x(t) & y(t) & z(t) & x(t)^2 & x(t)y(t) & \cdots & z(t)^5 \end{bmatrix}$$
4. **Sparse Regression via Sequential Thresholded Least-Squares**: Solve the sparse regression problem for the coefficient matrix $\Xi = [\xi_1 \; \xi_2 \; \xi_3]$ in the overdetermined system:
   $$\dot{X} = \Theta(X)\Xi$$
   using sequential thresholded least-squares or convex $l_1$-regularization (LASSO) to identify active terms for each row equation $\dot{x}_k = f_k(x) = \Theta(x^T)\xi_k$.

## Build order
1. Implement the Lorenz system numerical integrator using the specified parameters and initial conditions to generate state time-series data $X$ and derivative data $\dot{X}$. Depends on nothing.
2. Implement the library builder function that constructs $\Theta(X)$ containing all polynomial terms up to fifth order from the state data matrix $X$. Depends on Step 1.
3. Implement the sparse regression solver (sequential thresholded least-squares / LASSO) to solve $\dot{X} = \Theta(X)\Xi$ for the coefficient matrix $\Xi$. Depends on Step 2.
4. Extract and output the recovered coefficient corresponding to the $y$ term in the first row equation ($\dot{x}$ equation), which is the first element (or corresponding index) of the sparse vector $\xi_1$ multiplying the linear term $y$ in $\Theta(x^T)$. This scalar value is to be written out as `candidate_result`.

## Assumptions
- It is assumed that the time step, total integration time window, and sampling frequency used for generating the Lorenz trajectory match standard configurations sufficient to populate the regression matrices (e.g., integration via Runge-Kutta with a fine time step such as $\Delta t = 0.01$ over a sufficiently long interval on the attractor), as the paper text outlines the methodology without enumerating every integration parameter.