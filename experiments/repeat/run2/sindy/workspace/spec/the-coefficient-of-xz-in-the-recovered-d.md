## Equations / algorithm

1. **Lorenz System Simulation**: The chaotic Lorenz system is governed by the ordinary differential equations:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   Parameters are set to $\sigma = 10$, $\beta = 8/3$, and $\rho = 28$. Initial conditions are $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.

2. **Data Collection**: Generate state trajectories by integrating the Lorenz equations over a time interval $t \in [0, t_f]$ with a time step $\Delta t$ (e.g., $t_f = 20$, $\Delta t = 0.01$). Arrange the time-series snapshots into data matrices $X$ and $\dot{X}$ of size $m \times n$, where $n = 3$ and $m$ is the number of time samples.

3. **Library Construction**: Construct a library of candidate nonlinear functions $\Theta(X)$ up to fifth order in $(x, y, z)$. For three state variables, the polynomial library includes constant, linear, quadratic ($x^2, xy, xz, \dots$), cubic, quartic, and quintic terms:
   $$\Theta(X) = \begin{bmatrix} | & | & | & | & | & & | \\ x(t) & y(t) & z(t) & x(t)^2 & x(t)y(t) & \dots & z(t)^5 \\ | & | & | & | & | & & | \end{bmatrix}$$

4. **Sparse Regression (SINDy)**: Solve the sparse regression problem for the coefficient matrix $\Xi = [\xi_1 \; \xi_2 \; \xi_3]$ in the matrix equation:
   $$\dot{X} = \Theta(X)\Xi$$
   Each column vector $\xi_k$ corresponds to the sparse coefficient vector for the $k$-th row equation $\dot{x}_k = f_k(x) = \Theta(x^T)\xi_k$. Use sequential thresholded least-squares or convex $\ell_1$ minimization (LASSO) to promote sparsity, iterating least-squares regression with thresholding on the coefficients until active terms stabilize.

## Build order

1. **Step 1**: Implement the Lorenz system ODE right-right hand side function and a numerical integrator (e.g., `scipy.integrate.solve_ivp` or `odeint`) using parameters $\sigma=10$, $\beta=8/3$, $\rho=28$, and initial condition $x_0 = (-8, 7, 27)^T$.
2. **Step 2**: Generate time-series data matrices $X$ and numerical derivative matrices $\dot{X}$ (either via exact derivative evaluation from the vector field or high-precision numerical differentiation) sampled across the attractor.
3. **Step 3**: Construct the library evaluation function $\Theta(X)$ containing all polynomial terms up to degree 5 for the state variables $x$, $y$, and $z$.
4. **Step 4**: Implement the sequential thresholded least-squares sparse regression solver to compute the coefficient matrix $\Xi$ satisfying $\dot{X} = \Theta(X)\Xi$.
5. **Step 5**: Extract the coefficient corresponding to the $xz$ term in the second row equation ($\dot{y}$), and write out this scalar value as `candidate_result`.

## Assumptions

- It is assumed that the time span, sampling frequency, and integration time step for the Lorenz system simulation follow standard continuous-time chaotic attractor sampling conventions (e.g., $t_f = 20$ or longer with $\Delta t = 0.01$) to ensure sufficient coverage of the attractor for sparse regression.