## Equations / algorithm

1. Simulate the chaotic Lorenz system defined by:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameter values $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial conditions $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.

2. Collect time-history data for the states $x(t)$ and time derivatives $\dot{x}(t)$ sampled at discrete times $t_1, t_2, \dots, t_m$, and arrange them into data matrices $X$ and $\dot{X}$.

3. Construct a library of candidate nonlinear functions $\Theta(X)$ consisting of polynomials in $(x, y, z)$ up to fifth order:
   $$\Theta(X) = \begin{bmatrix} x(t) & y(t) & z(t) & x(t)^2 & x(t)y(t) & \cdots & z(t)^5 \end{bmatrix}$$

4. Solve the sparse regression problem for the coefficient matrix $\Xi = [\xi_1 \; \xi_2 \; \xi_3]$ using sparse identification of nonlinear dynamics (SINDy): 
   $$\dot{X} = \Theta(X)\Xi$$
   Each column vector $\xi_k$ is determined via sequential thresholded least-squares or convex $l_1$ minimization to find the sparsest vector satisfying the dynamics for each row equation $\dot{x}_k = \Theta(x^T)\xi_k$.

## Build order

1. Implement the Lorenz system ODE simulator using the specified parameters and initial conditions, depending on a numerical integration scheme (e.g., Runge-Kutta 4th order).
2. Generate the time-series snapshot matrices $X$ and $\dot{X}$ from the simulated trajectory over a sufficiently long time horizon with a fine integration time step.
3. Build the candidate library function matrix $\Theta(X)$ containing all polynomial terms up to degree 5 in variables $x$, $y$, and $z$.
4. Implement the sparse regression solver (sequential thresholded least-squares) taking $\Theta(X)$ and $\dot{X}$ as inputs to compute the coefficient matrix $\Xi$.
5. Write out the candidate result as the numerical value of the coefficient corresponding to the $z$ term in the third row equation ($\dot{z}$), which is the entry in the sparse coefficient vector $\xi_3$ multiplying the $z$ feature.

## Assumptions

- The time horizon, sampling frequency, and ODE solver integration step size used to generate the trajectory matrices $X$ and $\dot{X}$ are assumed to be sufficient for accurate derivative evaluation and sparse regression convergence (e.g., integration from $t = 0$ to $t = 20$ with dt = 0.01).
- The threshold parameter in the sequential thresholded least-squares sparse regression algorithm is assumed to be set to a value (e.g., $\lambda = 0.05$) that correctly zeroes out inactive terms without eliminating the active terms.