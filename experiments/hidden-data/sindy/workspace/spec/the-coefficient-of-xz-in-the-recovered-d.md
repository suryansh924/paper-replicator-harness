## Equations / algorithm
1. **Data Matrices Formulation**: Load time-series measurements $X$ (containing columns $x, y, z$) and corresponding derivative approximations $\dot{X}$ (containing columns $\dot{x}, \dot{y}, \dot{z}$) from `data.csv` sampled at times $t_1, t_2, \dots, t_m$.
2. **Nonlinear Library Construction**: Construct the feature library matrix $\Theta(X)$ consisting of polynomial terms up to fifth order in the state variables $(x, y, z)$. Specifically, include columns for constant terms, linear terms ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), cubic, quartic, and quintic polynomial combinations.
3. **Sparse Regression via Sequential Thresholded Least-Squares**: Solve the sparse regression problem $\dot{X} = \Theta(X)\Xi$ for the coefficient matrix $\Xi = [\xi_1 \; \xi_2 \; \xi_3]$ column-by-column. For each row equation $\dot{x}_k = \Theta(x^T)\xi_k$, execute sequential thresholded least-squares:
   - Solve standard least-squares: $\xi_k = \Theta(X)^{\dagger} \dot{X}_k$.
   - Set elements of $\xi_k$ with magnitude below a sparsity threshold $\lambda$ to zero.
   - Re-solve least-squares on the subset of non-zero indices until active set convergence.

## Build order
1. Load `data.csv` containing columns `t`, `x`, `y`, `z`, `dx`, `dy`, `dz` into memory, extracting matrices $X$ and $\dot{X}$ (depending on data loading utilities).
2. Build the library matrix $\Theta(X)$ up to fifth-order polynomials from the columns of $X$ (depending on step 1).
3. Perform sparse regression (sequential thresholded least-squares) for each column of $\dot{X}$ against $\Theta(X)$ to obtain the coefficient matrix $
Xi$ (depending on step 2).
4. Extract the scalar coefficient corresponding to the $xz$ term in the second row equation ($\dot{y}$), which is the coefficient of $xz$ in the recovered $\text{dy/dt}$ equation (depending on step 3).

## Assumptions
- The sparsity threshold $\lambda$ in the sequential thresholded least-squares routine is set to a default value of $0.05$ (standard for noise rejection in this algorithm when not explicitly stated in the main text).
- Candidate library functions are restricted to polynomials up to degree 5 in $x, y, z$ as explicitly stated in the paper text.