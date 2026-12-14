## Equations / algorithm
1. Simulate the chaotic Lorenz system defined by:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial condition $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.
2. Generate state trajectory data by integrating the system over time (e.g., from $t = 0$ to $t = 25$ with a time step of $\Delta t = 0.01$).
3. Collect state snapshots into a data matrix $X$ and compute or approximate the time derivative matrix $\dot{X}$.
4. Construct a nonlinear library matrix $\Theta(X)$ consisting of polynomial functions of the columns of $X$ up to fifth order (including constant, linear, quadratic terms like $x^2, xy, xz, y^2, yz, z^2$, up to fifth-order polynomials).
5. Solve the sparse regression problem $\dot{X} = \Theta(X)\Xi$ using sequential thresholded least-squares (or sparse regression via $\ell_1$ optimization) to find the sparse coefficient matrix $\Xi = [\xi_1, \xi_2, \xi_3]$.
6. Specifically, extract the coefficient vector $\xi_2$ corresponding to the second row equation $\dot{y} = f_2(x) = \Theta(x^T)\xi_2$.

## Build order
1. **Lorenz Simulator**: Implement the differential equations for the Lorenz system with parameters $\sigma=10$, $\beta=8/3$, $\rho=28$, and integrate using an ODE solver (e.g., `scipy.integrate.solve_ivp` or `odeint`) to produce time-series data $X$ and $\dot{X}$. Depends on nothing.
2. **Library Builder**: Implement the function library generator $\Theta(X)$ that takes state matrix $X$ of shape $(m, n)$ and constructs polynomial features up to fifth order. Depends on step 1.
3. **Sparse Regression Solver**: Implement sequential thresholded least-squares (or $\ell_1$ regularized sparse regression) to solve $\dot{X} = \Theta(X)\Xi$ for coefficient matrix $\Xi$. Depends on step 2.
4. **Candidate Extraction**: Run the regression on the Lorenz data matrices, isolate the column vector $\xi_2$ for the $\dot{y}$ equation, locate the row corresponding to the $xz$ feature, and output that numerical scalar value as `candidate_result`. Depends on step 3.

## Assumptions
- The integration time span is assumed to be $t \in [0, 25]$ with a step size of $\Delta t = 0.01$ (or equivalent dense sampling along the attractor) to ensure sufficient trajectory coverage of the attractor for sparse identification.