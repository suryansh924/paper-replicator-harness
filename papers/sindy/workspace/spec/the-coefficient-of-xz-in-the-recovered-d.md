## Equations / algorithm

1. **Lorenz System Definition**: The chaotic Lorenz system is given by:
   $$\dot{x} = \sigma(y - x)$$
   $$\dot{y} = x(\rho - z) - y$$
   $$\dot{z} = xy - \beta z$$
   with parameters $\sigma = 10$, $\beta = 8/3$, $\rho = 28$, and initial condition $(x_0, y_0, z_0)^T = (-8, 7, 27)^T$.

2. **Data Matrices Construction**: Collect time-series snapshots of the state vector $x(t) = [x(t), y(t), z(t)]^T$ at times $t_1, t_2, \dots, t_m$ and arrange into matrix $X$. Compute or obtain the time derivative matrix $\dot{X}$.

3. **Library of Candidate Functions**: Construct the library matrix $\Theta(X)$ containing polynomial terms up to fifth order in $(x, y, z)$:
   $$\Theta(X) = \begin{bmatrix} x(t) & y(t) & z(t) & x(t)^2 & x(t)y(t) & \dots & z(t)^5 \end{bmatrix}$$

4. **Sparse Regression via SINDy**: Solve the overdetermined sparse regression problem for the coefficient matrix $\Xi = [\xi_1 \, \xi_2 \, \xi_3]$:
   $$\dot{X} = \Theta(X)\Xi$$
   using sparse regression (such as sequential thresholded least-squares or LASSO) to determine the active terms for each row equation $\dot{x}_k = \Theta(x^T) \xi_k$.

5. **Target Evaluation**: Specifically, examine the coefficient corresponding to the $xz$ term in the second row equation ($\dot{y}$), which represents the term $(\rho - z)x = \rho x - xz$. The coefficient of $x$ is $\rho = 28$, and the coefficient of $xz$ is $-1$.

## Build order

1. **Numerical Integration of Lorenz System**: Implement the Lorenz differential equations using an adaptive time-stepping integrator to generate a clean trajectory $(X, \dot{X})$ from the specified initial condition and parameters. Depends on nothing.
2. **Feature Library Generation**: Implement the function builder that takes state matrix $X$ and constructs the polynomial library $\Theta(X)$ up to fifth degree. Depends on step 1.
3. **Sparse Regression Solver**: Implement the sparse regression algorithm (sequential thresholded least-squares) to solve $\dot{X} = \Theta(X)\Xi$. Depends on step 2.
4. **Coefficient Extraction and Verification**: Extract the identified coefficients from $\Xi$ for the $\dot{y}$ equation, specifically isolating the $x z$ term coefficient and verifying it meets the target value of $-1.0$ within the allowed tolerance. Depends on step 3.

## Assumptions

- **Integration Time Step and Span**: Assumed a default simulation time span (e.g., $t \in [0, 20]$ with a fine time step like $\Delta t = 0.01$ or adaptive integration) sufficient to densely sample the attractor without biasing the regression. Tested by checking that the identified coefficients do not change significantly with longer time series or finer sampling.