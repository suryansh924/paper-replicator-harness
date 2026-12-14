## Equations / algorithm

1. State variables and library construction:
   Given state measurements $X$ (with columns corresponding to $x, y, z$) and corresponding derivative measurements $\dot{X}$ (with columns $\dot{x}, \dot{y}, \dot{z}$), construct the candidate library $\Theta(X)$ consisting of polynomial functions up to fifth order in the variables $(x, y, z)$. For a three-dimensional system $(n=3)$, the library terms include constant, linear ($x, y, z$), quadratic ($x^2, xy, xz, y^2, yz, z^2$), cubic, quartic, and quintic terms.

2. Sparse regression via Sequential Thresholded Least-Squares (STLSQ):
   Solve the sparse regression problem for the coefficient matrix $\Xi$ in $\dot{X} = \Theta(X)\Xi$ by solving each row equation independently:
   $$\dot{x}_k = \Theta(x^T)\xi_k$$
   using sequential thresholded least-squares. Starting from the ordinary least-squares solution $\xi_k = (\Theta(X)^T \Theta(X))^{-1} \Theta(X)^T \dot{x}_k$, iteratively set coefficients below a threshold $\lambda$ to zero and re-solve least-squares on the remaining active columns until convergence.

## Build order

1. Load `data.csv` containing columns `t`, `x`, `y`, `z`, `dx`, `dy`, `dz`. Extract the state matrix $X$ (columns `x`, `y`, `z`) and the derivative matrix $\dot{X}$ (columns `dx`, `dy`, `dz`). Depends on: none.
2. Construct the polynomial library matrix $\Theta(X)$ up to fifth order using the columns of $X$. Depends on: Step 1.
3. Perform sparse regression (Sequential Thresholded Least-Squares) for the first row equation corresponding to $\dot{x}$, regressing $\dot{x}$ (column `dx`) against $\Theta(X)$ to obtain the sparse coefficient vector $\xi_1$. Depends on: Step 2.
4. From the coefficient vector $\xi_1$, extract the scalar value corresponding to the coefficient of the linear term $x$ in the recovered $\dot{x}$ equation (i.e., the coefficient of the $x$ term in the first row of $\Xi$), and write it out as `candidate_result`. Depends on: Step 3.

## Assumptions

- An STLSQ sparsification threshold $\lambda$ of $0.1$ is assumed for the sequential thresholded least-squares regression, as it robustly distinguishes active terms from zero coefficients in noise-contaminated SINDy implementations when not explicitly specified.