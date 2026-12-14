## Equations / algorithm

1. Simulate the chaotic Lorenz system using the equations of motion:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial condition $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.

2. Integrate the system over a time span from $t = 0$ to $t = 20$ with a time step of $\Delta t = 0.01$ using a standard numerical integrator (e.g., `ode45` or `RK45`).

3. Collect state snapshots into a data matrix $X$ of size $m \times 3$, where each row is $x^T(t_k) = [x(t_k), y(t_k), z(t_k)]$, and compute or obtain the corresponding derivative matrix $\dot{X}$ of size $m \times 3$.

4. Construct a library of candidate nonlinear functions $\Theta(X)$ comprising polynomial terms up to fifth order in $(x, y, z)$:
   $$\Theta(X) = \begin{bmatrix} | & | & | & | & | & & | \\ x(t) & y(t) & z(t) & x(t)^2 & x(t)y(t) & \cdots & z(t)^5 \\ | & | & | & | & | & & | \end{bmatrix}$$

5. Set up the sparse regression problem to determine the coefficient matrix $\Xi = [\xi_1, \xi_2, \xi_3]$ such that:
   $$\dot{X} = \Theta(X)\Xi$$

6. Solve for each sparse coefficient vector $\xi_k$ (for $k=1, 2, 3$) corresponding to each row equation using sequential thresholded least-squares or LASSO regression to discover the active right-hand-side terms.

## Build order

1. Implement the Lorenz system simulator taking parameters $\sigma=10$, $\beta=8/3$, $\rho=28$, and initial conditions $(-8, 7, 27)^T$ over $t \in [0, 20]$ with $\Delta t = 0.01$, yielding state matrix $X$ and derivative matrix $\dot{X}$. Depends on nothing.
2. Implement the library generator function that takes state matrix $X$ and constructs the polynomial feature library $\Theta(X)$ up to fifth order. Depends on Step 1.
3. Implement the sparse regression solver (sequential thresholded least-squares) to solve $\dot{X} = \Theta(X)\Xi$ for the coefficient matrix $\Xi$. Depends on Step 2.
4. Extract and write out the coefficient of the $z$ term in the recovered $\dot{z}$ equation (corresponding to the row for $\dot{z}$ and the column/term corresponding to $z$ in $\Theta(x)$) as `candidate_result`. Depends on Step 3.

## Assumptions

- The time span for simulation is assumed to be $t \in [0, 20]$ with a time step $\Delta t = 0.01$ to generate sufficient trajectory snapshots for accurate regression.