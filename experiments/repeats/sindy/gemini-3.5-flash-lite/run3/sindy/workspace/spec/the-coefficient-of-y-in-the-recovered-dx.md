## Equations / algorithm
1. Load the state matrix $X$ and derivative matrix $\dot{X}$ from `data.csv`, where columns correspond to time series of state variables $(x, y, z)$ and their derivatives $(\dot{x}, \dot{y}, \dot{z})$.
2. Construct the library of candidate nonlinear functions $\Theta(X)$ consisting of polynomials in $(x, y, z)$ up to fifth order. The library includes columns for constant, linear terms ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), cubic terms, quartic terms, and quintic terms.
3. Solve the sparse regression problem $\dot{X} = \Theta(X)\Xi$ column by column to find the sparse coefficient matrix $\Xi = [\xi_1 \; \xi_2 \; \xi_3]$. Each column $\xi_k$ corresponds to the governing equation for the time derivative of the $k$-th state variable, obtained via sparse regression (such as sequential thresholded least-squares or LASSO).
4. Extract the coefficient corresponding to the $y$ term in the recovered $\dot{x}$ equation (i.e., the term representing $\sigma(y - x)$ where the coefficient of $y$ is $\sigma$).

## Build order
1. Load `data.csv` into memory to obtain state data $X$ and derivative data $\dot{X}$. Depends on: file I/O availability.
2. Implement the polynomial feature library generator $\Theta(X)$ up to fifth order for input states $(x, y, z)$. Depends on: step 1.
3. Perform sparse regression on each column of $\dot{X}$ using $\Theta(X)$ as the feature matrix to obtain the coefficient matrix $\Xi$. Depends on: step 2.
4. Extract and output the scalar value representing the coefficient of the $y$ term in the first row equation ($\dot{x}$) from the estimated coefficient matrix $\Xi$, specifically the entry corresponding to the linear $y$ feature for $\dot{x}$. Depends on: step 3.