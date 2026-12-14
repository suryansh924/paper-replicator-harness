## Equations / algorithm
1. Load state measurements $X$ and derivative measurements $\dot{X}$ from `data.csv`, where columns correspond to time-series data for state variables $(x, y, z)$ and their derivatives $(\dot{x}, \dot{y}, \dot{z})$.
2. Construct the library of candidate nonlinear functions $\Theta(X)$ up to fifth-order polynomials in the state variables $x, y, z$. For a state vector $x = [x_1, x_2, x_3]^T$ (representing $x, y, z$), the library $\Theta(X)$ includes:
   - Constant term (column of ones)
   - Linear terms: $x_1, x_2, x_3$
   - Quadratic terms: $x_1^2, x_1x_2, x_1x_3, x_2^2, x_2x_3, x_3^2$
   - Cubic, quartic, and quintic polynomial combinations up to total degree 5.
3. Solve the sparse regression problem via sequential thresholded least-squares or convex $\ell_1$ minimization to determine the sparse coefficient matrix $\Xi = [\xi_1 \, \xi_2 \, \xi_3]$ satisfying $\dot{X} = \Theta(X)\Xi$.
4. Extract the coefficient vector for the third row equation corresponding to $\dot{z} = f_3(x) = \Theta(x^T)\xi_3$.

## Build order
1. Load `data.csv` to acquire the time-series matrices $X$ and $\dot{X}$, depending on file I/O utilities. Depends on nothing.
2. Build the candidate library matrix $\Theta(X)$ by computing all polynomial combinations up to degree 5 from the columns of $X$. Depends on Step 1.
3. Perform sparse regression (using sequential thresholded least squares or LASSO) to solve for the coefficient matrix $\Xi$ in $\dot{X} = \Theta(X)\Xi$. Depends on Step 2.
4. Extract the specific scalar coefficient corresponding to the $z$ term in the third equation governing $\dot{z}$ from the coefficient vector $\xi_3$, and write out this scalar value as `candidate_result`. Depends on Step 3.

## Assumptions
- A sequential thresholded least-squares algorithm with a sparsity threshold (e.g., $\lambda = 0.05$) is assumed for solving the sparse regression problem, as detailed in the supplementary code references of the paper.