## Equations / algorithm
1. Load state measurements $X$ and numerical derivatives $\dot{X}$ from `data.csv`, where columns correspond to time-series measurements of $(x, y, z)$ and $(\dot{x}, \dot{y}, \dot{z})$ respectively.
2. Construct the library of candidate nonlinear functions $\Theta(X)$ consisting of polynomial terms up to fifth order in the state variables $(x, y, z)$: constants, linear terms ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), cubic terms, quartic terms, and quintic terms.
3. Solve the sparse regression problem $\dot{X} = \Theta(X)\Xi$ column-by-column to find the sparse coefficient matrix $\Xi = [\xi_1, \xi_2, \xi_3]$. Each column $\xi_k$ corresponds to the governing equation for the $k$-th state derivative $\dot{x}_k = \Theta(x^T)\xi_k$, solved using sparse regression (such as sequential thresholded least-squares or LASSO).

## Build order
1. Load `data.csv` into memory, extracting time $t$, state matrices $X$ (containing columns for $x, y, z$), and derivative matrices $\dot{X}$ (containing columns for $\dot{x}, \dot{y}, \dot{z}$). Depends on: none.
2. Implement the library generation function $\Theta(X)$ to compute all polynomial combinations of the columns of $X$ up to fifth order. Depends on: Step 1.
3. Implement the sparse regression solver (sequential thresholded least-squares) to estimate the coefficient matrix $\Xi$ satisfying $\dot{X} = \Theta(X)\Xi$. Depends on: Step 2.
4. Extract and output the coefficient corresponding to the $y$ term in the recovered $\dot{x}$ equation (i.e., the term multiplying $y$ in the first row equation for $\dot{x}$), which corresponds to the entry for the linear $y$ feature in the first column vector $\xi_1$ of $\Xi$. Depends on: Step 3.