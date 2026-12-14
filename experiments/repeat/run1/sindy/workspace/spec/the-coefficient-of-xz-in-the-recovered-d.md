## Equations / algorithm
1. **Lorenz System Simulation**: The chaotic Lorenz system is governed by the ordinary differential equations:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   Parameters: $\sigma = 10$, $\beta = 8/3$, $\rho = 28$. Initial condition: $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.
   Simulate using an ODE solver (e.g., `ode45` or equivalent Runge-Kutta scheme) over a time span from $t = 0$ to $t = 20$ with a time step of $\Delta t = 0.01$, yielding $m$ snapshots.
2. **Data Matrices Construction**: Arrange the time history of states into matrix $X \in \mathbb{R}^{m \times 3}$ where each row is $x^T(t_i) = [x(t_i)\; y(t_i)\; z(t_i)]$, and the time derivatives into $\dot{X} \in \mathbb{R}^{m \times 3}$ where each row is $\dot{x}^T(t_i)$.
3. **Library Construction**: Construct the candidate library $\Theta(X)$ containing polynomial functions up to 5th order in $(x, y, z)$. Specifically, the library columns consist of:
   $$\Theta(X) = \begin{bmatrix} \mathbf{1} & X & X^{P2} & X^{P3} & X^{P4} & X^{P5} \end{bmatrix}$$
   where $X^{P2}$ contains all quadratic combinations ($x^2, xy, xz, y^2, yz, z^2$), and higher orders include cubic, quartic, and quintic combinations, resulting in $p$ candidate functions.
4. **Sparse Regression via Sequential Thresholded Least-Squares**: Solve the sparse regression problem for the coefficient matrix $\Xi = [\xi_1 \; \xi_2 \; \xi_3]$ in:
   $$\dot{X} = \Theta(X)\Xi$$
   For each column $\xi_k$ corresponding to row equation $\dot{x}_k$:
   - Solve least-squares: $\xi_k = \Theta(X)^{\dagger} \dot{X}_k$.
   - Threshold coefficients: set any element in $\xi_k$ with magnitude below a predefined threshold $\lambda$ to zero.
   - Re-solve least-squares using only the remaining non-zero indices until convergence of the active set.

## Build order
1. Implement the Lorenz system ODE simulator using the exact parameters ($\sigma = 10$, $\beta = 8/3$, $\rho = 28$, initial conditions $[-8, 7, 27]^T$) to generate state trajectory matrices $X$ and derivative matrices $\dot{X}$. Depends on nothing.
2. Construct the high-dimensional polynomial library function $\Theta(X)$ up to 5th order taking the state matrix $X$ as input. Depends on Step 1.
3. Implement the sequential thresholded least-squares sparse regression solver to compute the coefficient matrix $\Xi$ satisfying $\dot{X} = \Theta(X)\Xi$. Depends on Step 2.
4. Extract and output the specific coefficient value corresponding to the $xz$ term in the second row equation ($\dot{y}$), which is the entry in column 2, row corresponding to $xz$ in $\Xi$, as `candidate_result`. Depends on Step 3.

## Assumptions
- The time span for simulation is set from $t = 0$ to $t = 20$ with integration time step $\Delta t = 0.01$, capturing sufficient attractor dynamics for reliable regression.
- The sparsification threshold $\lambda$ in the sequential thresholded least-squares algorithm is chosen within the standard range (e.g., $0.05$ to $0.1$) to correctly isolate active terms without eliminating true coefficients.