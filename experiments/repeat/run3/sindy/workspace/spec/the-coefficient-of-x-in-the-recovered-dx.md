## Equations / algorithm

1. **Lorenz System Simulation**: Simulate the canonical chaotic Lorenz system defined by:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial conditions $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$. Integrate over a time span from $t = 0$ to $t = 20$ with a time step $\Delta t = 0.01$ using a fourth-order Runge-Kutta integrator.

2. **Data Matrix Construction**: Collect time-series snapshots of the state vector into data matrices $X$ and $\dot{X}$ of size $m \times n$ (where $n = 3$ states and $m$ time steps), where each row corresponds to a state snapshot $x^T(t_k)$ and its time derivative $\dot{x}^T(t_k)$.

3. **Library Construction**: Build a library of candidate nonlinear functions $\Theta(X)$ consisting of polynomials up to fifth order in $(x, y, z)$. The library columns include constant, linear ($x, y, z$), quadratic ($x^2, xy, xz, y^2, yz, z^2$), cubic, quartic, and quintic terms, resulting in a matrix of size $m \times p$.

4. **Sparse Regression (Sequential Thresholded Least-Squares)**: Solve the sparse regression problem for the coefficient matrix $\Xi = [\xi_1 \; \xi_2 \; \xi_3]$ in $\dot{X} = \Theta(X)\Xi$ by alternating between least-squares fits and hard thresholding of coefficients below a sparsity threshold $\lambda$.

## Build order

1. **Step 1 (Simulator)**: Implement the Lorenz differential equations and the Runge-Kutta numerical integrator to generate state trajectories $X(t)$ and analytic time derivatives $\dot{X}(t)$. Depends on no prior components.
2. **Step 2 (Library Generator)**: Implement the polynomial library builder $\Theta(X)$ up to fifth order taking state matrix $X$ as input. Depends on Step 1.
3. **Step 3 (Sparse Regression Solver)**: Implement sequential thresholded least-squares to solve $\dot{X} = \Theta(X)\Xi$ for coefficient matrix $\Xi$. Depends on Step 2.
4. **Step 4 (Candidate Extraction)**: Extract the coefficient corresponding to the $x$ term in the recovered equation for $\dot{x}$ (i.e., the entry in the first column of $\Xi$ corresponding to the linear basis function $x$). Depends on Step 3.

## Assumptions

- It is assumed that the time step $\Delta t = 0.01$ and time span $t \in [0, 20]$ used for simulation generate sufficient trajectory data on the attractor for accurate sparse regression.
- It is assumed that sequential thresholded least-squares uses a sparsity threshold $\lambda$ tuned to eliminate terms with coefficients below noise/residual significance while retaining the true active terms.