## Equations / algorithm

1. **Lorenz System Simulation**: Simulate the chaotic Lorenz system using the governing equations:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameter values $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial condition $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$. Integrate over a time span using an adaptive step-size ODE solver (e.g., `scipy.integrate.solve_ivp` with default tolerances or high precision like `rtol=1e-12`, `atol=1e-12`) from $t = 0$ to $t = 20$ with a time step sample rate yielding $m$ snapshots (e.g., $m = 10000$ points evenly spaced or sampled at $\Delta t = 0.01$).

2. **Data Matrix Construction**: Construct the state data matrix $X$ and derivative matrix $\dot{X}$ of size $m \times 3$ where each row corresponds to a time snapshot:
   $$X = \begin{bmatrix} x^T(t_1) \\ \vdots \\ x^T(t_m) \end{bmatrix}, \quad \dot{X} = \begin{bmatrix} \dot{x}^T(t_1) \\ \vdots \\ \dot{x}^T(t_m) \end{bmatrix}$$

3. **Library Construction**: Construct the library of candidate nonlinear functions $\Theta(X)$ up to fifth-order polynomials in $(x, y, z)$. The library columns consist of:
   $$\Theta(X) = \begin{bmatrix} \mathbf{1} & X & X^{P2} & X^{P3} & X^{P4} & X^{P5} \end{bmatrix}$$
   where $X^{P2}$ contains all quadratic combinations ($x^2, xy, xz, y^2, yz, z^2$), and similarly up to $P5$ for fifth-order terms, resulting in $p$ total candidate functions.

4. **Sparse Regression (SINDy / Sequentially Thresholded Least-Squares)**: Solve the sparse regression problem for the coefficient matrix $\Xi = [\xi_1 \; \xi_2 \; \xi_3]$ in:
   $$\dot{X} = \Theta(X)\Xi$$
   using sequential thresholded least-squares (STLSQ):
   - Initialize $\xi_k = \Theta(X)^+ \dot{X}_k$ using standard least-squares (backslash / pseudo-inverse).
   - Loop over thresholding iterations: set elements in $\xi_k$ with magnitude below a sparsity threshold $\lambda$ (e.g., $\lambda = 0.05$) to zero. Recompute least-squares regression on the remaining non-zero indices until support stabilization.

## Build order

1. **Step 1**: Implement the Lorenz system ODE RHS function using parameters $\sigma=10$, $\beta=8/3$, $\rho=28$, and set up the numerical time-integration routine (`solve_ivp`) from $t=0$ to $20$ starting at $(-8, 7, 27)^T$ to generate $m=10000$ state snapshots $X$ and analytical derivative snapshots $\dot{X}$. (Depends on nothing).
2. **Step 2**: Implement the library generation function taking state matrix $X$ ($m \times 3$) and returning $\Theta(X)$ ($m \times p$) containing all polynomial terms up to degree 5. (Depends on Step 1).
3. **Step 3**: Implement the sequential thresholded least-squares (STLSQ) sparse regression solver taking $\Theta(X)$, $\dot{X}$, and a threshold parameter $\lambda$, and outputting the sparse coefficient matrix $\Xi$. (Depends on Step 2).
4. **Step 4**: Run the complete pipeline (Steps 1-3), extract the third column of the recovered coefficient matrix $\Xi$ corresponding to the $\dot{z}$ equation, and write out the numerical value assigned to the coefficient of the $z$ term (which multiplies $-z$ in row 3, representing $-\beta$) as `candidate_result`. (Depends on Step 3).

## Assumptions

- **Integration time span and sample count**: Assumed a time span of $t \in [0, 20$] with $m = 10000$ sample points, as the paper states data are collected along chaotic trajectories without specifying exact duration or sample count; standard practices for Lorenz SINDy reproductions use sufficient trajectory length to cover the attractor densely.