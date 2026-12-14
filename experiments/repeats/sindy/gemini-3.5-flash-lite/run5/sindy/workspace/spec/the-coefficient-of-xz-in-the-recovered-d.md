## Equations / algorithm

1. **State and derivative data loading**: Load the time-series state matrix $X$ and derivative matrix $\dot{X}$ from `data.csv`. The matrices have columns corresponding to variables $(x, y, z)$ and rows corresponding to time snapshots $t_1, t_2, \dots, t_m$.
2. **Library construction**: Construct the library of candidate nonlinear functions $\Theta(X)$ consisting of polynomial terms up to fifth order in the state variables $(x, y, z)$. Specifically, $\Theta(X)$ includes:
   - Constant term (column of ones)
   - Linear terms: $x, y, z$
   - Quadratic terms: $x^2, xy, xz, y^2, yz, z^2$
   - Cubic, quartic, and quintic terms up to total degree 5.
3. **Sparse regression via sequential thresholded least-squares (STLSQ)**: Solve the sparse regression problem $\dot{X} = \Theta(X)\Xi$ column by column to find the sparse coefficient matrix $\Xi = [\xi_1, \xi_2, \xi_3]$. For each row equation $\dot{x}_k = \Theta(x^T)\xi_k$:
   - Initialize $\xi_k$ using standard least-squares: $\xi_k = (\Theta(X)^T \Theta(X))^{-1} \Theta(X)^T \dot{X}_k$.
   - Apply a thresholding operator to set coefficients below a chosen sparsification threshold $\lambda$ to zero.
   - Re-solve least-squares on the subset of active (non-zero) library terms.
   - Iterate until support (active terms) converges.

## Build order

1. **Data Ingestion Module**: Load `data.csv` into memory, extracting the state matrix $X$ (columns $x, y, z$) and the derivative matrix $\dot{X}$ (columns $dx, dy, dz$). Depends on the existence of `data.csv` supplied by the harness.
2. **Feature Library Constructor**: Build the matrix $\Theta(X)$ of polynomial candidate functions up to fifth order using the columns of $X$. Depends on Step 1.
3. **Sparse Regression Solver (STLSQ)**: Implement the sequential thresholded least-squares algorithm taking $\Theta(X)$, $\dot{X}$, and a sparsification threshold $\lambda$ to compute the coefficient matrix $\Xi$. Depends on Step 2.
4. **Target Extraction**: Extract the scalar coefficient corresponding to the $xz$ term in the equation for $\dot{y}$ (the second row equation of the system, coefficient of $xz$ in vector $\xi_2$). Write out this exact scalar value as `candidate_result`. Depends on Step 3.

## Assumptions

- It is assumed that the sequential thresholded least-squares (STLSQ) algorithm is used with a sparsification threshold $\lambda$ set to a standard operating value (e.g., $0.05$ to $0.1$) as described in the paper's supplementary code implementations for SINDy.