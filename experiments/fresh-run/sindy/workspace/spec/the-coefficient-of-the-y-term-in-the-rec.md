## Equations / algorithm
1. Lorenz System Simulation:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   Parameters: $\sigma = 10$, $\beta = 8/3$, $\rho = 28$. Initial conditions $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.
   Simulate using an adaptive time-step integrator (e.g., `ode45` in MATLAB or `scipy.integrate.solve_ivp` with default tolerances) over time interval $t \in [0, 20]$ with a time step sample rate yielding sufficient trajectory data (e.g., $\Delta t = 0.01$).
2. Data Matrix Construction:
   Collect state snapshots into matrix $X \in \mathbb{R}^{m \times 3}$ and corresponding derivatives into $\dot{X} \in \mathbb{R}^{m \times 3}$, where each row corresponds to state $(x, y, z)$ or derivative $(\dot{x}, \dot{y}, \dot{z})$ at time $t_i$.
3. Library Construction:
   Construct the library of candidate nonlinear functions $\Theta(X)$ including polynomials up to fifth order in $(x, y, z)$: constant, linear terms ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), up to fifth-order polynomial combinations.
4. Sparse Regression (Sequential Thresholded Least-Squares):
   Solve the linear system $\dot{X} = \Theta(X)\Xi$ for the coefficient matrix $\Xi = [\xi_1, \xi_2, \xi_3]$ using sequential thresholded least-squares:
   - Solve least-squares problem: $\xi_k = \Theta(X)^+ \dot{X}_k$.
   - Zero out coefficients below a preset sparsification threshold $\lambda$.
   - Re-solve least-squares on the remaining non-zero columns until convergence.

## Build order
1. Implement the Lorenz system ODE RHS function using the specified parameters ($\sigma=10, \beta=8/3, \rho=28$) and initial conditions. Depends on nothing.
2. Implement the numerical simulation routine to generate time-series state matrices $X$ and derivative matrices $\dot{X}$. Depends on Step 1.
3. Implement the polynomial library generator $\Theta(X)$ up to fifth order for state vectors of dimension 3. Depends on Step 2.
4. Implement the sparse regression solver (Sequential Thresholded Least-Squares) to solve for $\Xi$. Depends on Step 3.
5. Execute the full pipeline: simulate Lorenz trajectory, build $\Theta(X)$, solve for $\Xi$, and extract the coefficient corresponding to the $y$ term in the recovered $\dot{y}$ equation (the second row equation, corresponding to vector $\xi_2$), specifically the coefficient multiplying the linear term $y$. Write out this scalar value as `candidate_result`.

## Assumptions
- The integration time span is set to $t \in [0, 20]$ with a uniform sampling interval of $\Delta t = 0.01$ (total $m = 2000$ samples), matching standard continuous-time trajectory sampling for Lorenz attractors in dynamical systems validation.
- The sparsification threshold $\lambda$ in the sequential thresholded least-squares algorithm is set to $0.05$, which is standard for recovering clean integer coefficients from noiseless or low-noise trajectory data without eliminating true active terms.