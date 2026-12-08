## Equations / algorithm
1. Simulate the Lorenz system governed by the equations:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial conditions $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.
2. Collect time-history data matrices $X$ and $\dot{X}$ over a time span of $t \in [0, 20]$ with a time step of $\Delta t = 0.01$ using a numerical integrator (e.g., ode45).
3. Construct the library of candidate nonlinear functions $\Theta(X)$ consisting of polynomials up to fifth order in variables $(x, y, z)$. Specifically, the columns include constant, linear terms ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), up through fifth-order polynomial terms.
4. Solve the sparse regression problem via sequential thresholded least-squares or $\ell_1$ minimization to determine the sparse coefficient matrix $\Xi = [\xi_1 \; \xi_2 \; \xi_3]$ satisfying $\dot{X} = \Theta(X)\Xi$.

## Build order
1. Implement the Lorenz system simulator using the parameters and initial conditions stated above to generate state trajectories $X(t)$ and derivative trajectories $\dot{X}(t)$. Depends on: none.
2. Construct the library evaluation function that builds the matrix $\Theta(X)$ containing all polynomial candidate terms up to fifth order for given state data matrices. Depends on step 1.
3. Implement the sparse regression solver (sequential thresholded least-squares) to solve $\dot{X} = \Theta(X)\Xi$ for the coefficient matrix $\Xi$. Depends on step 2.
4. Extract and write out the numerical value of the coefficient corresponding to the $z$ term in the third row equation ($\dot{z}$), which is the entry in column 3, row corresponding to $z$ in the recovered coefficient matrix $\Xi$, as `candidate_result`. Depends on step 3.