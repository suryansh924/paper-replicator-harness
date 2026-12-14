## Equations / algorithm

1. **System Definition & Target Claim**: 
   The target claim addresses the second row of the Lorenz system governing $\dot{y}$, which is given by:
   $$\dot{y} = x(\rho - z) - y = \rho x - xy - y$$
   When expanded into polynomial terms, the coefficient of the $xz$ term corresponds to $-1$ (representing the coefficient of $xz$ in $\dot{y} = \rho x - y - xz$, noting the expansion of $x(\rho - z) = \rho x - xz$). Specifically, the target is the coefficient of the $xz$ feature in the recovered sparse weight vector $\xi_2$ for the second state variable ($y$).

2. **Library Construction ($\Theta(X)$)**:
   Construct a library of candidate nonlinear functions up to 5th order polynomials of the state variables $(x, y, z)$. For state matrix $X$ with columns $(x, y, z)$, $\Theta(X)$ includes:
   - Constant term ($1$)
   - Linear terms: $x, y, z$
   - Quadratic terms: $x^2, xy, xz, y^2, yz, z^2$
   - Higher-order polynomial terms up to degree 5.

3. **Sparse Regression via Sequential Thresholded Least-Squares (STLSQ)**:
   Solve the sparse regression problem:
   $$\dot{X} = \Theta(X)\Xi$$
   For each row $k$ corresponding to state derivative $\dot{x}_k$, solve for the sparse coefficient vector $\xi_k$ by iteratively performing least-squares regression and thresholding coefficients below a specified sparsity tolerance $\lambda$ until active terms converge.

## Build order

1. Load the provided `data.csv` containing columns `t`, `x`, `y`, `z`, `dx`, `dy`, `dz` where `dx`, `dy`, `dz` are numerical derivatives.
2. Construct the high-dimensional library matrix $\Theta(X)$ using polynomial combinations of the state columns ($x, y, z$) up to 5th order as specified in the SINDy algorithm.
3. Isolate the target derivative column corresponding to $\dot{y}$ (`dy`) from `data.csv`.
4. Perform sparse regression (such as sequential thresholded least-squares) on $\Theta(X)$ against `dy` to identify the sparse coefficient vector $\xi_2$.
5. Extract the numeric value of the coefficient corresponding specifically to the $xz$ term within the recovered coefficient vector $\xi_2$, and output this exact scalar as `candidate_result`.