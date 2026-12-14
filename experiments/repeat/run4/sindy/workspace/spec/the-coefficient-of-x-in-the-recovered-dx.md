## Equations / algorithm
1. Simulate the Lorenz system given by:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial conditions $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.
2. Integrate the system using a numerical solver (e.g., `ode45` or `scipy.integrate.solve_ivp`) over time interval $t \in [0, 50]$ with a time step of $\Delta t = 0.01$ (or adaptive time stepping, extracting snapshots on a regular grid or recording the adaptive steps).
3. Collect state snapshots into matrix $X$ and derivative snapshots into matrix $\dot{X}$, where each row corresponds to a time instance $t_m$.
4. Construct the library of candidate nonlinear functions $\Theta(X)$ consisting of polynomial terms up to fifth order in $(x, y, z)$:
   $$\Theta(X) = \begin{bmatrix} | & | & | & | & | & & | \\ x(t) & y(t) & z(t) & x(t)^2 & x(t)y(t) & \cdots & z(t)^5 \\ | & | & | & | & | & & | \end{bmatrix}$$
5. Solve the sparse regression problem for each column $\dot{x}_k$ of $\dot{X}$ to find the sparse coefficient vector $\xi_k$ satisfying $\dot{X} = \Theta(X)\Xi$ using sparse regression (sequential thresholded least-squares or LASSO).
6. Specifically, extract the coefficient corresponding to the linear $x$ term in the first row equation (governing $\dot{x}$), which represents the multiplier of $x$ in $\dot{x} = \sigma(y - x) = -\sigma x + \sigma y$.

## Build order
1. Implement the Lorenz system ODE RHS function using the specified parameters ($\sigma=10$, $\rho=28$, $\beta=8/3$) and integrate from initial state $(-8, 7, 27)^T$ over $t \in [0, 50]$ to generate time-series data $X$ and $\dot{X}$. Depends on nothing.
2. Build the library construction function that takes state matrix $X$ and generates the polynomial library $\Theta(X)$ up to fifth order. Depends on Step 1.
3. Implement the sparse regression solver (sequential thresholded least-squares or thresholded least squares via QR/lasso) to solve $\dot{X} = \Theta(X)\Xi$ for the coefficient matrix $\Xi$. Depends on Step 2.
4. Extract and output the scalar value representing the coefficient of the linear $x$ term in the first row equation of the recovered $\Xi$ matrix (the coefficient multiplying $x$ in the equation for $\dot{x}$), and assign this exact scalar to `candidate_result`. Depends on Step 3.

## Assumptions
- The time span for simulation is set to $t \in [0, 50]$ with a temporal resolution of $\Delta t = 0.01$, providing sufficient samples on the attractor for robust sparse regression.