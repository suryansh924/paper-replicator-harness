## Equations / algorithm
1. Load state measurements $X$ and derivative measurements $\dot{X}$ from `data.csv`, where columns correspond to time-series data for state variables $(x, y, z)$ and their derivatives $(\dot{x}, \dot{y}, \dot{z})$.
2. Construct the library of candidate nonlinear functions $\Theta(X)$ up to fifth-order polynomials in the state variables $(x, y, z)$. Specifically, $\Theta(X)$ includes columns for constant terms, individual state variables ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), cubic terms, up to fifth-order polynomial combinations.
3. Formulate the sparse regression problem for each row equation $k$ corresponding to the derivatives $\dot{x}_k = \Theta(X)\xi_k$, where $\xi_k$ is the sparse vector of coefficients for the $k$-th state equation.
4. Solve the sparse regression problem using sequential thresholded least-squares or sparse regression ($\ell_1$-regularization/LASSO) to determine the sparse coefficient matrix $\Xi = [\xi_1, \xi_2, \xi_3]$.
5. Extract the specific coefficient corresponding to the $z$ term in the third row equation ($\dot{z}$), which represents $-\beta$.

## Build order
1. Load `data.csv` into memory, parsing the columns `t`, `x`, `y`, `z`, `dx`, `dy`, `dz` into respective numpy arrays or matrices $X$ and $\dot{X}$ (depending on `dx`, `dy`, `dz` availability; depends on file I/O). Requires Pandas or NumPy.
2. Build the library matrix $\Theta(X)$ up to fifth-order polynomials using the state variables $x, y,$ and $z$ extracted from $X$ (depends on Step 1).
3. Implement the sparse regression solver (Sequential Thresholded Least-Squares or LASSO) to solve $\dot{X} = \Theta(X)\Xi$ for the coefficient matrix $\Xi$ (depends on Step 2).
4. Extract the scalar coefficient corresponding to the $z$ term in the equation for $\dot{z}$ (the coefficient of $z$ in row 3 of $\Xi$, corresponding to the $z$ predictor in $\dot{z} = xy - \beta z$) and output it as `candidate_result` (depends on Step 3).

## Assumptions
- The library function space $\Theta(X)$ includes polynomial terms up to fifth order in $x, y, z$ as explicitly stated in the paper text for the Lorenz system.