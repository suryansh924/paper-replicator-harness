## Equations / algorithm

1. **Lorenz System Simulation**: The chaotic Lorenz system is governed by the ordinary differential equations:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   Parameters are set to $\sigma = 10$, $\beta = 8/3$, and $\rho = 28$. Initial conditions are $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.

2. **Data Collection**: Simulate the system over a time span from $t = 0$ to $t = 20$ with a time step of $\Delta t = 0.01$ using an ODE solver (e.g., `scipy.integrate.solve_ivp` with default tolerances or `odeint`). Construct state data matrix $X$ of size $m \times n$ (where $n = 3$ and $m$ is the number of time samples) and derivative matrix $\dot{X}$ containing true or numerically computed time derivatives.

3. **Library Construction**: Construct a library of candidate nonlinear functions $\Theta(X)$ up to fifth-order polynomials in variables $(x, y, z)$. Specifically, $\Theta(X)$ includes columns for constant, linear terms ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), and higher-order polynomial terms up to degree 5.

4. **Sparse Regression via Sequential Thresholded Least-Squares**: Solve the sparse regression problem for each row equation:
   $$\dot{X} = \Theta(X)\Xi$$
   where $\Xi = [\xi_1, \xi_2, \xi_3]$ contains the sparse coefficient vectors. Using sequential thresholded least-squares:
   - Solve least-squares problem: $\xi_k = \Theta(X)^+ \dot{x}_k$.
   - Set coefficients below a sparsity threshold $\lambda$ (e.g., $\lambda = 0.05$) to zero.
   - Re-solve least-squares on the non-zero indices until convergence.

5. **Extraction**: Identify the specific coefficient corresponding to the $xz$ term in the second row equation ($\dot{y}$), which represents vector $\xi_2$.

## Build order

1. Implement the Lorenz system ODE RHS function using parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and set up the time domain integration from $0$ to $20$ with $\Delta t = 0.01$ from initial condition $(-8, 7, 27)^T$. Depends on: none.
2. Construct the data matrices $X$ (states $x, y, z$) and $\dot{X}$ (derivatives) from the simulation trajectory. Depends on: Step 1.
3. Build the library matrix $\Theta(X)$ containing polynomial basis functions up to 5th order for the state variables. Depends on: Step 2.
4. Implement the sequential thresholded least-squares sparse regression solver to compute the coefficient matrix $\Xi$. Depends on: Step 3.
5. Extract the numeric value of the coefficient of the $xz$ term in the second column vector $\xi_2$ (corresponding to the $\dot{y}$ equation) and write it out as `candidate_result`. Depends on: Step 4.

## Assumptions

- The time span $t \in [0, 20]$ and time step $\Delta t = 0.01$ are assumed for generating sufficient representative trajectory data on the attractor.
- A sequential thresholded least-squares threshold $\lambda = 0.05$ is assumed to isolate the active sparse terms.