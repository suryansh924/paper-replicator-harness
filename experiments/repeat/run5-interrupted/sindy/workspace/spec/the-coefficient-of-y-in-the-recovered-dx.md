## Equations / algorithm
1. Simulate the canonical chaotic Lorenz system using the governing equations:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameter values $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial condition $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.
2. Collect time-history data matrices $X$ and $\dot{X}$ sampled along trajectories on the attractor.
3. Construct the candidate library $\Theta(X)$ consisting of polynomial functions in $(x, y, z)$ up to fifth order (including constant, linear, quadratic terms such as $x^2$, $xy$, $xz$, $y^2$, $yz$, $z^2$, up to fifth-order polynomials).
4. Solve the sparse regression problem $\dot{X} = \Theta(X)\Xi$ using sequential thresholded least-squares or convex $\ell_1$ minimization (LASSO) to determine the sparse coefficient matrix $\Xi = [\xi_1 \, \xi_2 \, \xi_3]$, where each column $\xi_k$ represents the coefficients for the corresponding row equation $\dot{x}_k = f_k(x) = \Theta(x^T)\xi_k$.

## Build order
1. Implement the Lorenz system simulator using an adaptive time-step ODE solver to generate state time-series snapshots $X$ and derivative snapshots $\dot{X}$. (Depends on nothing)
2. Implement the feature library constructor to build $\Theta(X)$ containing all polynomial combinations of state variables up to fifth order. (Depends on Step 1)
3. Implement the sparse regression solver (sequential thresholded least-squares or LASSO) to solve $\dot{X} = \Theta(X)\Xi$ for the coefficient matrix $\Xi$. (Depends on Step 2)
4. Write out the entry corresponding to the coefficient of the $y$ term in the first row equation ($\dot{x}$ equation), which is the first element of vector $\xi_1$ multiplying the $(y - x)$ or individual $y$ candidate feature in the recovered expansion, as the scalar `candidate_result`. (Depends on Step 3)

## Assumptions
- It is assumed that the time-history data covers sufficient excursions across the Lorenz attractor to distinguish the active nonlinear terms from inactive ones during sparse regression.