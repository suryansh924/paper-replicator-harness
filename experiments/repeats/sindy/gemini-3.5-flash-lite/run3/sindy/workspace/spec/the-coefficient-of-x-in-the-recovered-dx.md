## Equations / algorithm

1. State measurement data matrix $X$ and derivative measurement data matrix $\dot{X}$ are loaded from `data.csv` with columns $(t, x, y, z, \dot{x}, \dot{y}, \dot{z})$.
2. Construct the library of candidate nonlinear functions $\Theta(X)$ up to fifth-order polynomials in state variables $(x, y, z)$:
   $$\Theta(X) = \begin{bmatrix} | & | & | & | & | & & | \\ x(t) & y(t) & z(t) & x(t)^2 & x(t)y(t) & \cdots & z(t)^5 \\ | & | & | & | & | & & | \end{bmatrix}$$
3. Solve the sparse regression problem for the coefficient matrix $\Xi = [\xi_1, \xi_2, \xi_3]$ using sparse regression (sequential thresholded least-squares or LASlasso-type $l_1$ minimization) satisfying:
   $$\dot{X} = \Theta(X)\Xi$$
4. Each column $\xi_k$ corresponds to the row equation $\dot{x}_k = \Theta(x^T) \xi_k$. Specifically, for the first state equation $\dot{x} = \sigma(y - x) = -\sigma x + \sigma y$, the coefficient of the $x$ term in $\xi_1$ corresponds to $-\sigma$.

## Build order

1. Load `data.csv` into memory, parsing columns for $t, x, y, z$ and their derivatives $\dot{x}, \dot{y}, \dot{z}$. Depends on nothing.
2. Construct the library matrix $\Theta(X)$ using polynomial combinations of the state columns $(x, y, z)$ up to degree 5. Depends on Step 1.
3. Perform sparse regression (such as sequential thresholded least-squares) to solve $\dot{X} = \Theta(X)\Xi$ for the coefficient matrix $\Xi$. Depends on Step 2.
4. Extract the coefficient of the linear term $x$ in the first row equation ($\dot{x}$) from the first column of the coefficient matrix $\Xi$, which corresponds to the entry multiplying $x$ in $\dot{x} = \sigma(y-x)$. Write this scalar value out as `candidate_result`. Depends on Step 3.

## Assumptions

- It is assumed that sequential thresholded least-squares with a default sparsification threshold (or equivalent LASSO regularization) is used to identify the sparse coefficients as outlined in the supplementary code references of the paper.