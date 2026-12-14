## Equations / algorithm

1. **Lorenz System Simulation**: Simulate the chaotic Lorenz system given by:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with canonical parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial condition $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$. Integrate over a time span using an adaptive step-size ODE solver.

2. **Data Matrices Construction**: Collect time-series snapshots of the state vector $x(t) = [x(t), y(t), z(t)]^T$ and compute or measure the time derivatives $\dot{x}(t)$. Arrange these into data matrices $X$ and $\dot{X}$ of dimension $m \times n$ (where $n=3$).

3. **Nonlinear Library Construction**: Construct the library matrix $\Theta(X)$ consisting of polynomial candidate functions up to fifth order in $(x, y, z)$. The library includes constant, linear terms ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), and higher-order polynomial terms up to degree 5.

4. **Sparse Regression via Sequential Thresholded Least-Squares**: Solve the overdetermined sparse regression problem:
   $$\dot{X} = \Theta(X)\Xi$$where $\Xi = [\xi_1, \xi_2, \xi_3]$ contains the sparse coefficient vectors for each row equation. Use sequential thresholded least-squares (or $\ell_1$-regularized LASSO regression) to eliminate coefficients below a specified sparsity threshold, isolating the active nonlinear terms.

## Build order

1. Implement the Lorenz system ODE RHS function and numerical time-integration routine to generate state trajectory data $X$ and derivative data $\dot{X}$. Depends on nothing.
2. Implement the feature library generator that constructs $\Theta(X)$ containing all polynomial terms up to fifth order from the state matrix $X$. Depends on Step 1.
3. Implement the sparse regression solver (sequential thresholded least-squares or LASSO) to solve $\dot{X} = \Theta(X)\Xi$ for the coefficient matrix $\Xi$. Depends on Step 2.
4. Extract and output the numerical value corresponding to the coefficient of the $(y - x)$ term (or equivalently, the coefficient of $y$) in the recovered first row equation ($\dot{x}$ equation) of $\Xi$.