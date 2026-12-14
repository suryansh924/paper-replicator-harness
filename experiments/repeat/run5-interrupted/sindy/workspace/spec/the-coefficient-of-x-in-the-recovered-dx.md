## Equations / algorithm
1. Simulate the canonical Lorenz system given by:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial conditions $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.
2. Collect time-history data over a time span of $t \in [0, 50]$ with a time step of $\Delta t = 0.01$ using a numerical ODE solver (e.g., `scipy.integrate.solve_ivp` with 'RK45').
3. Construct the state matrix $X$ and derivative matrix $\dot{X}$ of size $m \times n$ (where $n = 3$ and $m$ is the number of time steps), where each row contains the state or derivative snapshot.
4. Build a library of candidate nonlinear functions $\Theta(X)$ consisting of polynomials up to fifth order in $(x, y, z)$. Specifically, the library includes constant, linear terms ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), cubic, quartic, and quintic terms.
5. Solve the sparse regression problem using sequential thresholded least-squares (or LASSO) to determine the sparse coefficient matrix $\Xi$ satisfying $\dot{X} = \Theta(X)\Xi$:
   $$\dot{x}_k = f_k(x) = \Theta(x^T) \xi_k$$ 
   where each column $\xi_k$ represents the sparse coefficient vector for the $k$-th state equation.

## Build order
1. Implement the Lorenz system ODE RHS function and generate the simulation trajectory matrices $X$ and $\dot{X}$ using the specified parameters and time span. Depends on nothing.
2. Construct the polynomial library function $\Theta(X)$ up to fifth order taking state matrix $X$ as input. Depends on step 1.
3. Implement the sequential thresholded least-squares sparse regression solver to compute the coefficient matrix $\Xi$ from $\Theta(X)$ and $\dot{X}$. Depends on step 2.
4. Extract and output the numerical value corresponding to the coefficient of the $x$ term in the recovered $\dot{x}$ equation (i.e., the entry in $\Xi$ corresponding to the linear feature $x$ for the first row equation $\dot{x}$). Depends on step 3.