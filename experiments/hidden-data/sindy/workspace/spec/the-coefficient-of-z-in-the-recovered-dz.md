## Equations / algorithm

1. Load the state matrix $X$ and derivative matrix $\dot{X}$ from `data.csv`. The columns of $X$ correspond to the state variables $(x, y, z)$, and the columns of $\dot{X}$ correspond to $(\dot{x}, \dot{y}, \dot{z})$.
2. Construct the library of candidate nonlinear functions $\Theta(X)$ consisting of polynomials up to fifth order in the state variables $(x, y, z)$. Specifically, $\Theta(X)$ includes:
   - Constant term (column of ones)
   - Linear terms: $x, y, z$
   - Quadratic terms: $x^2, xy, xz, y^2, yz, z^2$
   - Cubic terms: $x^3, x^2y, x^2z, xy^2, xyz, xz^2, y^3, y^2z, yz^2, z^3$
   - Higher-order polynomial terms up to degree 5.
3. Solve the sparse regression problem for each row equation using sequential thresholded least-squares or sparse regression (or LASSO / convex $\ell_1$ minimization) to find the sparse coefficient matrix $\Xi = [\xi_1 \; \xi_2 \; \xi_3]$ satisfying:
   $$\dot{X} = \Theta(X)\Xi$$
   where each column vector $\xi_k$ represents the active coefficients for the $k$-th row equation $\dot{x}_k = f_k(x) = \Theta(x^T)\xi_k$.
4. Extract the specific coefficient corresponding to the $z$ term in the third row equation ($\dot{z} = xy - \beta z$).

## Build order

1. **Data Loading Module**: Load `data.csv` into memory and extract the numerical arrays for the state matrix $X$ (columns $x, y, z$) and the derivative matrix $\dot{X}$ (columns $\dot{x}, \dot{y}, \dot{z}$). Depends on the existence of `data.csv` in the working directory.
2. **Library Construction Module**: Build the candidate function library matrix $\Theta(X)$ up to fifth-order polynomials from the state matrix $X$. Depends on Step 1.
3. **Sparse Regression / Optimization Module**: Solve the sparse regression problem $\dot{X} = \Theta(X)\Xi$ to obtain the sparse coefficient matrix $\Xi$. Depends on Step 2.
4. **Target Extraction Step**: Extract the scalar coefficient corresponding to the linear $z$ term in the third row equation (the coefficient of $z$ in $\dot{z}$) from the third column vector $\xi_3$ of the coefficient matrix $\Xi$, and write out this exact floating-point scalar value as `candidate_result`. Depends on Step 3.

## Assumptions

- It is assumed that the candidate library $\Theta(X)$ includes polynomials up to fifth order as explicitly stated in the Lorenz system section of the paper, and that sequential thresholded least-squares (or standard sparse regression as outlined in the text and Code 1 of the SI Appendix) is used to determine the sparse coefficient matrix $\Xi$.