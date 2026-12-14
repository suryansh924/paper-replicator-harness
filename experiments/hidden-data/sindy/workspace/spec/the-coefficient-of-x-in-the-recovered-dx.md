## Equations / algorithm

1. State equation for the Lorenz system (row 1, corresponding to $\dot{x}$):
   $$\dot{x} = \sigma(y - x) = -\sigma x + \sigma y$$
   The target parameter is the coefficient of $x$ in the recovered $\dot{x}$ equation, which corresponds to $-\sigma$ (canonical value $-10$).

2. Library construction:
   Construct a library of candidate nonlinear functions $\Theta(X)$ consisting of polynomial terms up to fifth order in the state variables $(x, y, z)$. Specifically, the columns include:
   - Constant term (1)
   - Linear terms: $x, y, z$
   - Quadratic terms: $x^2, xy, xz, y^2, yz, z^2$
   - Higher-order polynomial terms up to 5th degree: $x^3, x^2y, \dots, z^5$

3. Sparse regression via sequential thresholded least-squares:
   Solve the matrix equation $\dot{X} = \Theta(X)\Xi$ to obtain the sparse coefficient matrix $\Xi = [\xi_1, \xi_2, \xi_3]$. For each column vector $\xi_k$ corresponding to the $k$-th state equation, use sequential thresholded least-squares:
   - Step A: Solve least-squares problem $\xi_k = \Theta(X)^{\dagger} \dot{X}_k$.
   - Step B: Threshold coefficients: set any coefficients in $\xi_k$ with magnitude below a predefined sparsification threshold $\lambda$ to zero.
   - Step C: Re-solve least-squares on the subset of non-zero indices.
   - Repeat until support stability is reached.

## Build order

1. Load `data.csv`, extracting columns `t`, `x`, `y`, `z`, `dx`, `dy`, `dz` into state matrix $X$ and derivative matrix $\dot{X}$. Depends on: none.
2. Construct the library matrix $\Theta(X)$ using polynomial features up to fifth order of the columns of $X$. Depends on: Step 1.
3. Perform sparse regression (sequential thresholded least-squares) to identify the sparse coefficient matrix $\Xi$, solving $\dot{X} = \Theta(X)\Xi$. Depends on: Step 2.
4. Extract `candidate_result`, defined precisely as the scalar coefficient corresponding to the linear $x$ term in the first row equation of the recovered dynamical system (i.e., the entry in the sparse coefficient matrix $\Xi$ for the row corresponding to feature $x$ and column corresponding to state $\dot{x}$). Depends on: Step 3.

## Assumptions

- Sequential thresholded least-squares sparsification threshold $\lambda$ is set to a default value of $0.05$ (standard default in SINDy implementations for moderately noisy data when exact threshold is unstated in the main text).