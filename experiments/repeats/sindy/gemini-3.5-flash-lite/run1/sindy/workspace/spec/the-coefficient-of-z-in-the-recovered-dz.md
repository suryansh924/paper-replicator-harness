## Equations / algorithm
1. **Data loading**: Load the supplied `data.csv` containing columns `t`, `x`, `y`, `z`, `dx`, `dy`, `dz` representing state measurements and their time derivatives.
2. **Library construction**: Construct the library of candidate nonlinear functions $\Theta(X)$ using polynomial terms up to fifth order in the state variables $(x, y, z)$. Specifically, for each time snapshot, include:
   - Constant term (1)
   - Linear terms: $x, y, z$
   - Quadratic terms: $x^2, xy, xz, y^2, yz, z^2$
   - Higher-order polynomial terms up to fifth order (e.g., $x^3, x^2y, \dots, z^5$).
3. **Sparse regression (SINDy algorithm)**:
   - Solve the sparse regression problem $\dot{X} = \Theta(X)\Xi$ to find the sparse coefficient matrix $\Xi = [\xi_1, \xi_2, \xi_3]$.
   - Each column $\xi_k$ corresponds to the governing equation for the time derivative of the $k$-th state variable, obtained via sequential thresholded least-squares or convex $\ell_1$ optimization.

## Build order
1. Load `data.csv` into memory, extracting the state matrix $X$ (comprising columns $x, y, z$) and the derivative matrix $\dot{X}$ (comprising columns $dx, dy, dz$). Depends on: availability of `data.csv`.
2. Construct the library matrix $\Theta(X)$ by evaluating all polynomial combinations of $x, y, z$ up to fifth order for each row in $X$. Depends on: Step 1.
3. Solve the sparse regression problem $\dot{X} = \Theta(X)\Xi$ column-by-column to obtain the coefficient matrix $\Xi$. Depends on: Step 2.
4. Extract the coefficient corresponding to the $z$ term in the third row equation ($\dot{z}$ row, specifically the coefficient multiplying the linear $z$ term in $\xi_3$), and write it out as `candidate_result`. Depends on: Step 3.

## Assumptions
- It is assumed that sequential thresholded least-squares (or standard sparse regression thresholding) is used with a default sparsification threshold calibrated to isolate active terms, as standard in the SINDy implementation when detailed threshold hyperparameters are omitted from the main text.