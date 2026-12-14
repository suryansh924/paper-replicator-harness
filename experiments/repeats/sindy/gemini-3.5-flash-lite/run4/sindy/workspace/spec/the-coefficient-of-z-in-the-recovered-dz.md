## Equations / algorithm
1. Load state measurements $X$ and derivative measurements $\dot{X}$ from `data.csv`, where columns correspond to time-series data for state variables $(x, y, z)$ and their derivatives $(\dot{x}, \dot{y}, \dot{z})$.
2. Construct the library of candidate nonlinear functions $\Theta(X)$ up to fifth-order polynomials in the state variables $(x, y, z)$. Specifically, $\Theta(X)$ includes constant, linear terms ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), cubic terms, quartic terms, and quintic terms.
3. Solve the sparse regression problem via sequential thresholded least-squares or sparse optimization to determine the sparse coefficient matrix $\Xi = [\xi_1 \; \xi_2 \; \xi_3]$ satisfying $\dot{X} = \Theta(X)\Xi$.
4. Extract the sparse coefficient vector $\xi_3$ corresponding to the third row equation $\dot{z} = \Theta(x^T)\xi_3$.

## Build order
1. Load `data.csv` into memory, extracting the state matrix $X$ (columns $x, y, z$) and the derivative matrix $\dot{X}$ (columns $\dot{x}, \dot{y}, \dot{z}$). Depends on nothing (file input).
2. Construct the library matrix $\Theta(X)$ by evaluating polynomial combinations up to fifth order of the columns of $X$. Depends on Step 1.
3. Solve the sparse regression problem $\dot{X} = \Theta(X)\Xi$ to obtain the coefficient matrix $\Xi$. Depends on Step 2.
4. Extract the coefficient corresponding to the $z$ term in the third row equation ($\dot{z}$), which is the coefficient of the linear $z$ term within vector $\xi_3$ of matrix $\Xi$, and write out this scalar value as `candidate_result`. Depends on Step 3.

## Assumptions
- The sparse regression threshold and optimization hyperparameters follow standard sequential thresholded least-squares defaults as referenced in Code 1 of the paper's SI Appendix.