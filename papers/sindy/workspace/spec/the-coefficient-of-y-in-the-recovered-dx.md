## Equations / algorithm
1. **Lorenz system governing equations:**
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with canonical parameter values $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial conditions $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.

2. **Data matrices construction:**
   Collect snapshots of state $x(t)$ and time derivative $\dot{x}(t)$ at times $t_1, t_2, \dots, t_m$ into matrices $X$ and $\dot{X}$ of size $m \times n$.

3. **Nonlinear library construction:**
   Construct candidate library $\Theta(X)$ containing polynomials up to 5th order in $(x, y, z)$:
   $$\Theta(X) = \begin{bmatrix} x(t) & y(t) & z(t) & x(t)^2 & x(t)y(t) & \dots & z(t)^5 \end{bmatrix}$$

4. **Sparse regression via sequential thresholded least-squares:**
   Solve the regression problem $\dot{X} = \Theta(X)\Xi$ to find sparse coefficient matrix $\Xi = \begin{bmatrix} \xi_1 & \xi_2 & \xi_3 \end{bmatrix}$, where each $\xi_k$ determines the active terms for row equation $\dot{x}_k = \Theta(x^T)\xi_k$.

## Build order
1. **Simulate Lorenz trajectory:** Implement numerical integration of the Lorenz equations using the specified parameters and initial conditions to generate time-series data $x(t)$ and $\dot{x}(t)$ (depends on no prior steps).
2. **Construct feature library:** Build the matrix $\Theta(X)$ from the simulated state data $X$ up to 5th-order polynomials (depends on Step 1).
3. **Solve sparse regression:** Perform sparse regression (sequential thresholded least-squares or $\ell_1$ minimization) to determine the coefficient vector $\xi_2$ for the $\dot{y}$ equation (depends on Step 2).
4. **Extract coefficient value:** Extract the coefficient corresponding to the $y$ term in $\xi_2$ (which represents $-\sigma$ or related coefficient structure depending on exact equation formulation) and verify it matches $10.0$ within $0.03\%$ relative accuracy (depends on Step 3; skipping straight to this step breaks because no regression or library data exists).

## Assumptions
- The integration time span, time step $\Delta t$, and total number of samples $m$ are chosen sufficiently dense to capture the attractor dynamics accurately without under-resolving high-frequency variations.