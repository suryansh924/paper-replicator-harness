## Equations / algorithm

1. **Lorenz System Simulation**: Simulate the standard chaotic Lorenz equations:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial conditions $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$. Integrate over a time span (e.g., $t \in [0, 20]$ with a time step $\Delta t = 0.01$ or adaptive stepping) to generate state trajectory matrices $X$ and derivative matrices $\dot{X}$.

2. **Library Construction**: Construct the candidate library of nonlinear functions $\Theta(X)$ up to fifth-order polynomials in $(x, y, z)$:
   $$\Theta(X) = \begin{bmatrix} | & | & | & | & | & \dots & | \\ x(t) & y(t) & z(t) & x(t)^2 & x(t)y(t) & \dots & z(t)^5 \\ | & | & | & | & | & \dots & | \end{bmatrix}$$

3. **Sparse Regression (SINDy via Sequential Thresholded Least-Squares)**:
   Solve the sparse regression problem for the coefficient matrix $\Xi = [\xi_1, \xi_2, \xi_3]$ in:
   $$\dot{X} = \Theta(X)\Xi$$
   Iteratively perform least-squares regression followed by hard thresholding on the coefficients below a sparsification threshold $\lambda$ until active terms converge.

## Build order

1. Implement the Lorenz system numerical integrator producing state snapshot matrix $X$ and derivative matrix $\dot{X}$ using the specified parameters and initial conditions. Depends on: none.
2. Implement the polynomial library generator function $\Theta(X)$ up to degree 5 for input state matrix $X$. Depends on: step 1.
3. Implement the sequential thresholded least-squares sparse regression solver to compute the coefficient matrix $\Xi$ from $\Theta(X)$ and $\dot{X}$. Depends on: step 2.
4. Extract and output the coefficient of the $(y - x)$ term in the recovered $\dot{x}$ equation (which corresponds to the coefficient of the $y$ term minus the coefficient of the $x$ term in the first row of $\Xi$, or directly from the recovered sparse vector $\xi_1$ mapping to candidate functions $(y-x)$ or individual terms $y$ and $x$) as the scalar `candidate_result`. Depends on: step 3.

## Assumptions

- The sparsification threshold $\lambda$ in sequential thresholded least-squares is set to a default value (e.g., $0.1$) that correctly eliminates inactive terms without removing active terms given noiseless or low-noise trajectory data.