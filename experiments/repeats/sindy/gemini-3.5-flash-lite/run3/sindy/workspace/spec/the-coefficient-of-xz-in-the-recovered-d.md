## Equations / algorithm
1. **Data Loading and Representation**: Load the time history of states $X$ and numerical derivatives $\dot{X}$ from `data.csv`. The state vector at time $t$ is $x(t) = [x(t), y(t), z(t)]^T$, and the dataset comprises $m$ time snapshots.
2. **Feature Library Construction**: Construct the candidate library of nonlinear functions $\Theta(X)$ containing polynomials in $(x, y, z)$ up to fifth order. The columns of $\Theta(X)$ include constant terms, linear terms ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), cubic terms, up to fifth-order polynomial combinations.
3. **Sparse Regression Optimization (SINDy)**: Solve the sparse regression problem for the coefficient matrix $\Xi = [\xi_1, \xi_2, \xi_3]$ in the equation $\dot{X} = \Theta(X)\Xi$ using sequential thresholded least-squares or LASSO-based convex $l_1$ minimization. Each column $\xi_k$ corresponds to the sparse coefficient vector for the $k$-th row equation $\dot{x}_k = f_k(x) = \Theta(x^T)\xi_k$.
4. **Model Extraction**: Extract the identified governing equations by mapping the non-zero coefficients in $\Xi$ back to their respective library terms in $\Theta(x^T)$. Specifically, locate the row corresponding to the $\dot{y}$ equation (second row) and identify the coefficient associated with the $xz$ feature column.

## Build order
1. Write a data loading module that reads `data.csv` to construct the state matrix $X$ (with columns corresponding to $x, y, z$) and the derivative matrix $\dot{X}$ (with columns corresponding to $\dot{x}, \dot{y}, \dot{z}$). Depends on: none (relies on supplied `data.csv`).
2. Write a feature library builder function that takes the state matrix $X$ and generates the library matrix $\Theta(X)$ consisting of polynomial terms up to degree 5 in $(x, y, z)$. Depends on Step 1.
3. Implement the sparse regression solver (sequential thresholded least-squares / sparsifying loop with thresholding parameter $\lambda$) to solve $\dot{X} = \Theta(X)\Xi$ for the coefficient matrix $\Xi$. Depends on Step 2.
4. Extract and return the specific scalar value corresponding to the coefficient of the $xz$ term in the recovered $\dot{y}$ equation (the element of $\xi_2$ corresponding to the $xz$ column of $\Theta$). Depends on Step 3.

## Assumptions
- A sparse regression thresholding parameter $\lambda$ (or LASSO regularization parameter) is chosen appropriately to eliminate irrelevant terms while retaining the correct active terms (such as $xz$ in $\dot{y}$), adhering to standard SINDy implementation defaults.