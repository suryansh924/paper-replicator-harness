## Equations / algorithm

1. Load the state time-history matrix $X$ and derivative matrix $\dot{X}$ from `data.csv`. The columns of $X$ correspond to state variables $(x, y, z)$ sampled at times $t_1, t_2, \dots, t_m$, and $\dot{X}$ contains the corresponding numerical time derivatives $(\dot{x}, \dot{y}, \dot{z})$.
2. Construct the library of candidate nonlinear functions $\Theta(X)$ up to fifth-order polynomials in the state variables $(x, y, z)$: 
   $$\Theta(X) = \left[ \begin{matrix} 1 & X & X^{P2} & X^{P3} & X^{P4} & X^{P5} \end{matrix} \right]$$
   where $X^{P2}$ contains all quadratic combinations (e.g., $x^2, xy, xz, y^2, yz, z^2$), $X^{P3}$ contains all cubic combinations, up to fifth-order terms.
3. Solve the sparse regression problem for the coefficient matrix $\Xi = [\xi_1 \, \xi_2 \, \xi_3]$ using sparse identification of nonlinear dynamics (SINDy) via sequential thresholded least-squares: 
   $$\dot{X} = \Theta(X)\Xi$$
   For each column equation $\dot{x}_k = \Theta(x^T)\xi_k$, perform least-squares regression followed by thresholding coefficients below a sparsity tolerance $\lambda$ iteratively until active terms converge.
4. Extract the coefficient corresponding to the $x$ term in the first row equation ($\dot{x} = \sigma(y - x) = -\sigma x + \sigma y$), which is the coefficient of $x$ in $\xi_1$.

## Build order

1. **Data Ingestion Module**: Load `data.csv` using standard CSV reading utilities into matrices $X$ and $\dot{X}$ containing columns $t, x, y, z, \dx, \dy, \dz$. Depends on no prior modules.
2. **Library Construction Module**: Build the library matrix $\Theta(X)$ up to fifth-order polynomial terms from the state columns of $X$. Depends on Step 1.
3. **Sparse Regression Solver**: Implement sequential thresholded least-squares regression to solve $\dot{X} = \Theta(X)\Xi$ for the sparse coefficient matrix $\Xi$. Depends on Step 2.
4. **Scalar Extraction**: Isolate the first column of the coefficient matrix $\Xi$, corresponding to the $\dot{x}$ equation, locate the row corresponding to the linear candidate function $x$, and write out this scalar value as `candidate_result`. Depends on Step 3.