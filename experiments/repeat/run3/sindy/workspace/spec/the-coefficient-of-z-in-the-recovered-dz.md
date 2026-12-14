## Equations / algorithm

1. **Lorenz System Simulation**: Simulate the chaotic Lorenz system using the equations:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameters $\sigma = 10$, $\rho = 28$, $\beta = 8/3$, and initial conditions $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$. Integrate over a time span (e.g., from $t = 0$ to $t = 20$ with a time step of $\Delta t = 0.01$). Collect state snapshots into a data matrix $X$ of size $m \times n$ (where $n = 3$) and time derivative snapshots into $\dot{X}$.

2. **Library Construction**: Construct a library of candidate nonlinear functions $\Theta(X)$ consisting of polynomials up to fifth order in $(x, y, z)$. Specifically, include columns for constant terms, linear terms ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), up to fifth-order polynomial terms.

3. **Sparse Regression (SINDy)**: Solve the sparse regression problem for the coefficient matrix $\Xi = [\xi_1 \; \xi_2 \; \xi_3]$ via sparse least-squares regression (e.g., sequential thresholded least-squares): 
   $$\dot{X} = \Theta(X)\Xi$$
   Each column $\xi_k$ represents the sparse coefficient vector for the $k$-th row equation $\dot{x}_k = f_k(x) = \Theta(x^T)\xi_k$.

## Build order

1. Implement the numerical simulation of the Lorenz system with parameters $\sigma = 10$, $\rho = 28$, $\beta = 8/3$, and initial conditions $(-8, 7, 27)^T$ to generate state matrix $X$ and derivative matrix $\dot{X}$. Depends on nothing.
2. Construct the library matrix $\Theta(X)$ containing polynomial functions up to fifth order in the state variables $(x, y, z)$. Depends on step 1.
3. Implement the sparse regression optimizer (sequential thresholded least-squares) to solve $\dot{X} = \Theta(X)\Xi$ for the coefficient matrix $\Xi$. Depends on step 2.
4. Extract and write out the numerical value corresponding to the coefficient of the $z$ term in the third row equation ($\dot{z}$), which is the entry in the sparse coefficient vector $\xi_3$ corresponding to the basis function $z$ (or $-\beta z$), representing candidate_result.