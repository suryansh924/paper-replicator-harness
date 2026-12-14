## Equations / algorithm
1. **Data Loading and Representation**: Load the time history of states $X$ and numerical derivatives $\dot{X}$ from `data.csv`. The state vector at time $t_i$ is $x(t_i) = [x_1(t_i), x_2(t_i), x_3(t_i)]^T$, corresponding to $(x, y, z)$.
2. **Library Construction**: Construct the candidate library matrix $\Theta(X)$ consisting of polynomial terms up to fifth order in the state variables $(x, y, z)$. The columns include constant, linear terms ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), up to fifth-order polynomial combinations.
3. **Sparse Regression (Sequential Thresholded Least-Squares)**: Solve the sparse regression problem $\dot{X} = \Theta(X)\Xi$ to find the sparse coefficient matrix $\Xi = [\xi_1 \; \xi_2 \; \xi_3]$. Each column $\xi_k$ represents the sparse coefficients for the $k$-th row equation $\dot{x}_k = f_k(x) = \Theta(x^T)\xi_k$.
4. **Thresholding**: Apply sequential thresholding to eliminate coefficients below a small sparsity threshold $\lambda$, solving standard least-squares on the active columns iteratively until support converges.

## Build order
1. Load `data.csv` containing columns `t`, `x`, `y`, `z`, `dx`, `dy`, `dz` into memory. Depending on the pipeline, construct $X = [x, y, z]$ and $\dot{X} = [dx, dy, dz]$. (Depends on: none)
2. Construct the polynomial library matrix $\Theta(X)$ up to fifth order from the columns of $X$. (Depends on: Step 1)
3. Perform sparse regression via sequential thresholded least-squares on each column of $\dot{X}$ independently using $\Theta(X)$ to obtain the coefficient matrix $\Xi$. (Depends on: Step 2)
4. Extract the coefficient of the $xz$ term in the recovered equation for $\dot{y}$ (the second row equation, corresponding to vector $\xi_2$) and write out this scalar value as `candidate_result`. (Depends on: Step 3)

## Assumptions
- The sequential thresholded least-squares sparsification threshold is set to a default value (e.g., $\lambda = 0.05$) standard for noiseless or moderately noisy low-dimensional attractor recovery, as the exact threshold value is omitted from the main text.