## Equations / algorithm
1. Simulate the canonical Lorenz system given by:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with canonical parameter values $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial conditions $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$. Integrate over time interval $t \in [0, 20]$ with a time step $\Delta t = 0.01$ using an adaptive step-size Runge-Kutta integrator (e.g., `scipy.integrate.solve_ivp` with 'RK45').
2. Construct data matrices $X$ and $\dot{X}$ from the simulation trajectory snapshots such that each row corresponds to a time sample.
3. Build a library of candidate nonlinear functions $\Theta(X)$ consisting of polynomials up to fifth order in the variables $(x, y, z)$, including constant, linear terms ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), cubic, quartic, and quintic terms.
4. Solve the sparse regression problem using sequential thresholded least-squares (or LASSO / sparse regression via convex $\ell_1$ minimization) to identify the sparse coefficient matrix $\Xi$ satisfying:
   $$\dot{X} = \Theta(X)\Xi$$
   Specifically, for each row equation $\dot{x}_k = \Theta(x^T) \xi_k$, iterate least-squares regression with thresholding on the coefficient vector elements until active terms converge.

## Build order
1. Implement the Lorenz system ODE RHS function and numerical time-integration routine to generate the state trajectory matrix $X$ and derivative matrix $\dot{X}$. Depends on nothing.
2. Implement the feature library generator function taking state matrix $X$ and constructing polynomial combinations up to degree 5 for $\Theta(X)$. Depends on Step 1.
3. Implement the sparse regression solver (sequential thresholded least-squares) taking $\Theta(X)$ and $\dot{X}$ to output the coefficient matrix $\Xi$. Depends on Step 2.
4. Extract and output the scalar value representing the coefficient of the linear $x$ term in the recovered equation for $\dot{x}$ (corresponding to the first column vector $\xi_1$ of $\Xi$, specifically the entry multiplying the $x$ candidate function in $\dot{x} = \sigma(y - x) = -\sigma x + \sigma y$).