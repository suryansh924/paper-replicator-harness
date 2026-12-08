## Equations / algorithm

1. **Lorenz System Simulation**: Simulate the canonical chaotic Lorenz system defined by:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   using parameter values $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial condition $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$. Integrate over a time span (e.g., $t \in [0, 20]$ with a time step $\Delta t = 0.01$ using an adaptive Runge-Kutta integrator like `scipy.integrate.solve_ivp` or `odeint`).

2. **Data Matrices Construction**: Collect time-series snapshots of the state vector $x(t) = [x(t), y(t), z(t)]^T$ at times $t_1, t_2, \dots, t_m$ and arrange them into a data matrix $X$ of size $m \times 3$, and obtain the corresponding derivative matrix $\dot{X}$ of size $m \times 3$ either analytically from the vector field or via numerical differentiation/total variation regularization.

3. **Library Construction**: Construct a library of candidate nonlinear functions $\Theta(X)$ consisting of polynomials up to fifth order in $(x, y, z)$. Specifically, $\Theta(X)$ includes:
   - Constant term (column of ones)
   - Linear terms: $x, y, z$
   - Quadratic terms: $x^2, xy, xz, y^2, yz, z^2$
   - Higher-order polynomial terms up to degree 5 (e.g., $x^3, x^2y, \dots, z^5$).

4. **Sparse Regression (SINDy / Sequential Thresholded Least-Squares)**:
   Solve the sparse regression problem for the coefficient matrix $\Xi = [\xi_1, \xi_2, \xi_3]$ in:
   $$\dot{X} = \Theta(X)\Xi$$
   using sequential thresholded least-squares (or LASSO) to determine the sparse vectors $\xi_k$ for each row equation $\dot{x}_k = \Theta(x^T)\xi_k$. Specifically, for the first row equation corresponding to $\dot{x} = \sigma(y - x)$, solve for $\xi_1$ such that the active terms correspond to $y$ and $x$.

## Build order

1. **Step 1 (Simulation)**: Implement the Lorenz system ODE RHS function and numerical integrator to generate state history matrices $X$ and derivative matrices $\dot{X}$. Depends on nothing.
2. **Step 2 (Library Generation)**: Implement the feature library builder that takes state matrix $X$ and constructs polynomial feature columns up to degree 5. Depends on Step 1.
3. **Step 3 (Sparse Regression Optimizer)**: Implement the sequential thresholded least-squares or sparse regression solver to compute coefficient matrix $\Xi$ from $\Theta(X)$ and $\dot{X}$. Depends on Step 2.
4. **Step 4 (Extraction of Target Scalar)**: Extract the scalar coefficient corresponding to the $y$ term in the recovered $\dot{x}$ equation (i.e., the coefficient of the $y$ term in the first column vector $\xi_1$ of $\Xi$, which multiplies the candidate function $y$). Write out this single scalar value as `candidate_result`.

## Assumptions

- **Simulation Time Span and Sampling Rate**: Assumed a time interval of $t \in [0, 20]$ with a uniform sampling step of $\Delta t = 0.01$ (or generated via adaptive integration and interpolated/sampled sufficiently) to ensure a well-conditioned overdetermined system matrix $m \times p$. (Tested by checking convergence and conditioning of $\Theta(X)$).
- **Sparsity Threshold in Regression**: Assumed a sparse regression threshold parameter (e.g., threshold $\lambda = 0.05$ or similar in sequential thresholded least squares) tuned to eliminate spurious terms while retaining active terms. (Tested by verifying that exactly the correct nonzero support set of the Lorenz equations is recovered).