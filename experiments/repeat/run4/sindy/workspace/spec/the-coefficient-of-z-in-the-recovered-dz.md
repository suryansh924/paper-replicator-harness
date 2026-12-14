## Equations / algorithm

1. Simulate the chaotic Lorenz system using the equations:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial condition $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$. Integrate over a time span from $t = 0$ to $t = 20$ with a time step of $\Delta t = 0.01$ using an adaptive step-size ODE solver (e.g., `ode45`).

2. Collect the state snapshots into a data matrix $X$ of size $m \times n$ (where $n = 3$ and $m$ is the number of time steps) and compute or simulate the corresponding derivative matrix $\dot{X}$.

3. Construct a library of candidate nonlinear functions $\Theta(X)$ consisting of polynomials up to fifth order in $(x, y, z)$. Specifically, $\Theta(X)$ includes:
   - Constant term (column of ones)
   - Linear terms: $x, y, z$
   - Quadratic terms: $x^2, xy, xz, y^2, yz, z^2$
   - Cubic, quartic, and quintic polynomial terms up to degree 5.

4. Solve the sparse regression problem via sequential thresholded least-squares or $\ell_1$-regularized optimization (LASSO) for each column vector $\xi_k$ of the coefficient matrix $\Xi = [\xi_1 \; \xi_2 \; \xi_3]$ in the equation:
   $$\dot{X} = \Theta(X)\Xi$$
   where each $\xi_k$ determines the active terms for the corresponding row equation $\dot{x}_k = f_k(x) = \Theta(x^T) \xi_k$.

## Build order

1. Implement the Lorenz system ODE RHS function and numerical time integration routine to generate time-series state data $X$ and derivative data $\dot{X}$, depending on the specified parameters ($\sigma=10$, $\beta=8/3$, $\rho=28$) and initial conditions. Relies on: base numerical computing libraries (`numpy`, `scipy`).
2. Implement the library generator function that takes state matrix $X$ and constructs the polynomial feature library $\Theta(X)$ up to fifth order. Relies on Step 1.
3. Implement the sparse regression solver (sequential thresholded least-squares) to solve $\dot{X} = \Theta(X)\Xi$ for the coefficient matrix $\Xi$. Relies on Step 2.
4. Execute the complete pipeline to obtain $\Xi$ and extract the entry corresponding to the coefficient of $z$ in the third row equation ($\dot{z}$ equation), which is the coefficient of the $z$ term in $\xi_3$. Write out this scalar value as `candidate_result`.