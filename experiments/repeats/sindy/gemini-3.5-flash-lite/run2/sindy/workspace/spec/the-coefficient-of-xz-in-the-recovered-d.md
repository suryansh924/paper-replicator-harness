## Equations / algorithm

1. **Data loading and derivative preparation**: Load state time-series data $X$ and numerical derivatives $\dot{X}$ from `data.csv`, where columns correspond to time $t$, states $x, y, z$, and their derivatives $\dot{x}, \dot{y}, \dot{z}$.
2. **Library construction**: Build the candidate library matrix $\Theta(X)$ containing polynomial terms up to 5th order in state variables $(x, y, z)$. Specifically, the library includes constant terms, linear terms ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), cubic, quartic, and quintic terms.
3. **Sparse regression via sequential thresholded least-squares**: For each state equation row $\dot{x}_k = f_k(x) = \Theta(x^T) \xi_k$ (where $k \in \{1, 2, 3\}$ corresponding to $x, y, z$), solve the sparse regression problem:
   $$\dot{X}_k = \Theta(X) \xi_k$$
   using sequential thresholded least-squares (sparsification with a threshold $\lambda$, e.g., $\lambda = 0.1$, solving least-squares and zeroing out coefficients below the threshold iteratively until convergence).

## Build order

1. Write a data loading module that reads `data.csv` into memory, separating the time vector $t$, the state matrix $X$ (columns $x, y, z$), and the derivative matrix $\dot{X}$ (columns $\dot{x}, \dot{y}, \dot{z}$). Depends on nothing.
2. Write a library construction function that takes the state matrix $X$ and generates the polynomial library matrix $\Theta(X)$ up to 5th order. Depends on Step 1.
3. Implement the sequential thresholded least-squares sparse regression solver to compute coefficient vectors $\Xi = [\xi_1 \; \xi_2 \; \xi_3]$ satisfying $\dot{X} = \Theta(X)\Xi$. Depends on Step 2.
4. Extract and output the coefficient corresponding to the $xz$ term in the recovered $\dot{y}$ equation (the second row of $\Xi$, associated with the column in $\Theta(X)$ representing the product $xz$).

## Assumptions

- The sparsification threshold (e.g., $\lambda = 0.1$) used in the sequential thresholded least-squares procedure is set to cleanly isolate the active terms without eliminating true coefficients or retaining spurious noise terms.