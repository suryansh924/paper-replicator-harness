## Equations / algorithm

1. **Lorenz System Simulation**: Simulate the canonical Lorenz equations to generate state trajectories:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   using parameter values $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial condition $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$. Collect $m$ snapshots over time into state matrix $X \in \mathbb{R}^{m \times 3}$ and derivative matrix $\dot{X} \in \mathbb{R}^{m \times 3}$.

2. **Library Construction**: Construct a library of candidate nonlinear functions $\Theta(X)$ comprising polynomials in $(x, y, z)$ up to fifth order. The columns include constant, linear terms ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), up to fifth-order polynomial terms.

3. **Sparse Regression via Sequential Thresholded Least-Squares**: Solve the sparse regression problem $\dot{X} = \Theta(X)\Xi$ column by column to find sparse coefficient vectors $\xi_k$ for each row equation $\dot{x}_k = \Theta(x^T)\xi_k$.
   - Solve least-squares problem: $\xi = \left(\Theta^T \Theta\right)^{-1} \Theta^T \dot{X}_k$
   - Threshold small coefficients below a specified sparsification tolerance $\lambda$, setting them to zero.
   - Repeat least-squares on the remaining non-zero terms until active set converges.

## Build order

1. Implement the Lorenz system numerical integrator (e.g., using an adaptive ODE solver like `ode45`) with the specified parameters and initial conditions, depending on nothing.
2. Construct the data matrices $X$ and $\dot{X}$ from the simulated trajectory, depending on step 1.
3. Build the polynomial feature library matrix $\Theta(X)$ up to fifth order for the state variables $(x, y, z)$, depending on step 2.
4. Implement the sequential thresholded least-squares sparse regression solver to identify the coefficient matrix $\Xi$, depending on step 3.
5. Extract and output the scalar value representing the coefficient of the $y - x$ term corresponding to the first state equation $\dot{x}$, specifically the coefficient of $x$ in the recovered $\dot{x}/(y-x)$ or directly the coefficient of the $x$ term in the first row of $\Xi$ associated with the $-10$ multiplier of $(y-x)$, which evaluates to the coefficient of $x$ in the recovered $\dot{x}$ equation (namely, $-10$), depending on step 4.

## Assumptions

- The sparsification threshold $\lambda$ in sequential thresholded least-squares is assumed to be set to a value between $0.01$ and $0.1$ (e.g., $\lambda = 0.05$) to correctly select active terms without eliminating true coefficients.
- The time step for simulation is assumed to be $\Delta t = 0.01$ with a total integration time sufficient to capture the attractor dynamics (e.g., $T = 20$ seconds, yielding $m = 2000$ or more sample points).
- The library $\Theta(X)$ is strictly limited to polynomial terms up to fifth order as stated in the text.