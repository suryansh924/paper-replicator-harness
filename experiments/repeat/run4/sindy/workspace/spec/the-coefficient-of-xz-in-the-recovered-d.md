## Equations / algorithm

1. **Lorenz System Definition**: The chaotic Lorenz system is governed by the ordinary differential equations:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   where parameters are set to $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial conditions are $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.

2. **Data Collection and Library Construction**:
   - Simulate the Lorenz system over a time span to collect state snapshots arranged in a matrix $X$ and derivative snapshots in $\dot{X}$.
   - Construct a candidate nonlinear library $\Theta(X)$ consisting of polynomial terms up to degree 5 in variables $(x, y, z)$, including constant, linear, quadratic ($x^2, xy, y^2, \dots$), cubic, quartic, and quintic terms.

3. **Sparse Regression via Sequential Thresholded Least-Squares (SINDy)**:
   - Solve the regression problem $\dot{X} = \Theta(X)\Xi$ to find the sparse coefficient matrix $\Xi = [\xi_1 \; \xi_2 \; \xi_3]$.
   - Each column $\xi_k$ represents the sparse coefficient vector for the $k$-th row equation $\dot{x}_k = \Theta(x^T)\xi_k$, determined by iteratively solving least-squares regression and thresholding coefficients below a chosen sparsity tolerance.

## Build order

1. Implement the Lorenz system ODE right-hand side and an ordinary differential equation numerical integrator (e.g., `scipy.integrate.solve_ivp` with high tolerance, such as `rtol=1e-8`, `atol=1e-8`) to generate training trajectories starting from $(-8, 7, 27)^T$ over a specified time window (e.g., $t \in [0, 25]$ with a fine time step $\Delta t = 0.01$). Depends on: nothing.
2. Construct the data matrices $X$ and $\dot{X}$ from the integrated trajectory, where $X$ contains state snapshots and $\dot{X}$ contains either evaluated derivative vectors or numerically/total-variation differentiated values. Depends on: Step 1.
3. Build the library generator function that takes state data $X$ and computes polynomial feature columns up to the 5th degree in $(x, y, z)$ to form the library matrix $\Theta(X)$. Depends on: Step 2.
4. Implement the sequential thresholded least-squares sparse regression solver to estimate the coefficient matrix $\Xi$ satisfying $\dot{X} = \Theta(X)\Xi$ using an iterative least-squares solve combined with coefficient hard-thresholding. Depends on: Step 3.
5. Extract and output the numerical value corresponding to the coefficient of the $xz$ term in the recovered $\dot{y}$ equation (the second row equation, corresponding to column $\xi_2$), which is the single scalar `candidate_result`. Depends on: Step 4.

## Assumptions

- It is assumed that the time integration span is $t \in [0, 25]$ with a constant time step of $\Delta t = 0.01$, and that the sequential thresholded least-squares sparsity threshold is tuned appropriately (e.g., threshold $\lambda = 0.05$) to recover the exact sparse support without removing the true active terms.