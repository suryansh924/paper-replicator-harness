## Equations / algorithm
1. True Lorenz system: 
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameters $\sigma = 10$, $\beta = 8/3 \approx 2.666667$, $\rho = 28$, and initial conditions $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.
2. Data collection matrices:
   Collect time-history data sampled at times $t_1, t_2, \dots, t_m$ into state matrix $X$ and derivative matrix $\dot{X}$.
3. Library construction:
   Construct a library of candidate nonlinear functions $\Theta(X)$ consisting of polynomials in $(x, y, z)$ up to 5th order:
   $$\Theta(X) = \begin{bmatrix} x(t) & y(t) & z(t) & x(t)^2 & x(t)y(t) & \dots & z(t)^5 \end{bmatrix}$$
4. Sparse regression (SINDy):
   Solve the overdetermined system for the sparse coefficient matrix $\Xi = [\xi_1 \; \xi_2 \; \xi_3]$ via sparse regression (such as sequential thresholded least-squares or $\ell_1$-regularized LASSO optimization):
   $$\dot{X} = \Theta(X)\Xi$$
   Each column $\xi_k$ determines the active terms for the corresponding row equation $\dot{x}_k = f_k(x) = \Theta(x^T)\xi_k$.

## Build order
1. **Lorenz Simulator**: Implement numerical integration (e.g., via ODE solver) of the Lorenz equations with parameters $\sigma=10, \beta=8/3, \rho=28$ from initial condition $(-8, 7, 27)^T$ to generate time-series trajectory data $X$ and compute derivative data $\dot{X}$. Depends on nothing.
2. **Feature Library Generator**: Construct the library matrix $\Theta(X)$ containing polynomial terms up to 5th order given state data $X$. Depends on Step 1.
3. **Sparse Regression Solver**: Implement sparse regression (sequential thresholded least-squares or LASSO) to solve $\dot{X} = \Theta(X)\Xi$ for coefficients $\Xi$. Depends on Steps 1 and 2.
4. **Coefficient Extractor**: Extract the coefficient of $z$ in the recovered $\dot{z}$ equation (corresponding to the $-\beta$ term multiplying $z$ in $\dot{z} = xy - \beta z$) and verify it matches $-2.6665$ within the $0.03\%$ relative accuracy tolerance. Depends on Step 3.

## Assumptions
- An integration time span, time step $\Delta t$, and total number of samples $m$ are chosen standardly (e.g., integration from $t=0$ to $t=20$ with $\Delta t = 0.01$ or similar fine mesh) to sufficiently capture the attractor dynamics without explicit enumeration in the text.