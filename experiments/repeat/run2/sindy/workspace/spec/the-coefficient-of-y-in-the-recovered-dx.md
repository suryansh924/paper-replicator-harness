## Equations / algorithm
1. Simulate the canonical chaotic Lorenz system using standard parameters: $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial conditions $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$. Integrate using a numerical solver (e.g., explicit Runge-Kutta 4th order, `scipy.integrate.solve_ivp` or equivalent) over a time span from $t = 0$ to $t = 25$ with a fixed time step $\Delta t = 0.001$, yielding state trajectory matrices $X = [x(t_1), x(t_2), \dots, x(t_m)]^T$.
2. Compute or evaluate the time derivative matrix $\dot{X}$ corresponding to the states $X$. For clean data, $\dot{X}$ is obtained directly from the Lorenz right-hand-side equations evaluating at $X$.
3. Construct the candidate library matrix $\Theta(X)$ consisting of polynomial terms up to fifth order in variables $(x, y, z)$. Specifically, $\Theta(X)$ includes constant ($1$), linear ($x, y, z$), quadratic ($x^2, xy, xz, y^2, yz, z^2$), cubic, quartic, and quintic polynomial terms.
4. Solve the sparse regression problem $\dot{X} = \Theta(X)\Xi$ via sequential thresholded least-squares or LASSO (or $l_1$-regularized sparse regression) to obtain the sparse coefficient matrix $\Xi = [\xi_1 \, \xi_2 \, \xi_3]$. Each column $\xi_k$ represents the sparse coefficients for the corresponding row equation $\dot{x}_k = f_k(x) = \Theta(x^T)\xi_k$.
5. Extract the coefficient of the $y$ term in the recovered $\dot{x}$ equation (corresponding to the first row equation $\dot{x} = \sigma(y - x)$), which specifically represents the coefficient multiplying the $y$ term (equal to $\sigma$).

## Build order
1. Implement the Lorenz system simulator taking parameters $\sigma, \beta, \rho$ and initial state, returning state time-series matrices $X$ and derivative matrices $\dot{X}$. Depends on nothing.
2. Implement the polynomial library generator function $\Theta(X)$ that takes state matrix $X$ (with columns $x, y, z$) and builds up to 5th-order polynomial feature columns. Depends on step 1.
3. Implement the sparse regression solver (sequential thresholded least-squares or LASSO regression) that solves $\dot{X} = \Theta(X)\Xi$ for sparse coefficient matrix $\Xi$. Depends on step 2.
4. Run the full pipeline: simulate the Lorenz system, construct $\Theta(X)$, solve for $\Xi$, and write out as `candidate_result` the scalar value corresponding to the coefficient of the $y$ term in the first row equation ($\dot{x}$ equation) of the recovered sparse coefficient matrix $\Xi$.

## Assumptions
- The integration time span is set from $t = 0$ to $t = 25$ with a time step $\Delta t = 0.001$ to generate sufficient sample snapshots along the attractor.