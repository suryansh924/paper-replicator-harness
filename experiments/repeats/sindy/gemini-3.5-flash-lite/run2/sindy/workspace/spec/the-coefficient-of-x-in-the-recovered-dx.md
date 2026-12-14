## Equations / algorithm
1. Load state measurements $X$ and derivative measurements $\dot{X}$ from `data.csv`, where columns correspond to time series of state variables $(x, y, z)$ and their derivatives $(\dot{x}, \dot{y}, \dot{z})$.
2. Construct a library of candidate nonlinear functions $\Theta(X)$ comprising polynomial terms up to fifth order in $(x, y, z)$, specifically including constant, linear terms ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), and higher-order polynomial terms up to $z^5$.
3. Solve the sparse regression problem via sequential thresholded least-squares or convex $\ell_1$ optimization to find the sparse coefficient matrix $\Xi = [\xi_1 \; \xi_2 \; \xi_3]$ satisfying $\dot{X} = \Theta(X)\Xi$.
4. Extract the sparse coefficient vector $\xi_1$ corresponding to the first row equation $\dot{x} = \Theta(x^T)\xi_1$.

## Build order
1. Load `data.csv` into memory, parsing columns `t`, `x`, `y`, `z`, `dx`, `dy`, `dz` into numpy arrays representing state matrix $X$ and derivative matrix $\dot{X}$. Depends on: external data file `data.csv` provided by harness.
2. Construct the library matrix $\Theta(X)$ by evaluating all polynomial combinations of columns of $X$ up to the 5th degree. Depends on: Step 1.
3. Perform sparse regression for each column of $\dot{X}$ against $\Theta(X)$ to obtain the coefficient matrix $\Xi$. Depends on: Step 2.
4. Extract the coefficient corresponding to the $x$ term in the first column vector $\xi_1$ (representing the linear coefficient of $x$ in the equation for $\dot{x} = \sigma(y - x)$, specifically the coefficient multiplying $x$). Write this single scalar float value out as `candidate_result`. Depends on: Step 3.

## Assumptions
- The thresholding parameter in sequential thresholded least-squares or the regularization parameter in $\ell_1$ optimization is tuned appropriately to isolate the true active terms without explicit numeric values stated in the main text.