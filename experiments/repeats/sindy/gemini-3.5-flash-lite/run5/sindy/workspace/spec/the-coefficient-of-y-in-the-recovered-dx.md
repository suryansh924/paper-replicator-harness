## Equations / algorithm

1. Load the state matrix $X$ and derivative matrix $\dot{X}$ from `data.csv`. The columns of $X$ correspond to state variables $(x, y, z)$.
2. Construct the library of candidate nonlinear functions $\Theta(X)$ up to fifth-order polynomials in the state variables $(x, y, z)$. Specifically, $\Theta(X)$ includes columns for constant terms, individual state variables ($x, y, z$), quadratic terms ($x^2, xy, xz, y^2, yz, z^2$), cubic terms, up to fifth-order polynomial combinations as described in the text: 
$$\Theta(X) = \begin{bmatrix} x(t) & y(t) & z(t) & x(t)^2 & x(t)y(t) & \cdots & z(t)^5 \end{bmatrix}$$
3. Formulate the sparse regression problem for the coefficient matrix $\Xi = \begin{bmatrix} \xi_1 & \xi_2 & \xi_3 \end{bmatrix}$ governing the system $\dot{X} = \Theta(X)\Xi$.
4. Solve for each column vector $\xi_k$ corresponding to each row equation $\dot{x}_k = f_k(x) = \Theta(x^T)\xi_k$ using sparse regression (such as sequential thresholded least-squares or LASSO) to determine the active nonlinear terms.

## Build order

1. Load `data.csv` into memory, extracting the state arrays for $x, y, z$ and their corresponding numerical derivatives $\dot{x}, \dot{y}, \dot{z}$ (depending on whether derivative columns are provided directly or computed via total variation regularization from state data).
2. Construct the library matrix $\Theta(X)$ up to fifth-order polynomial terms in $x, y,$ and $z$, ensuring column ordering matches the standard polynomial enumeration used in the paper.
3. Execute the sparse regression optimization routine (sequential thresholded least-squares) for each equation row to obtain the coefficient matrix $\Xi$.
4. Extract and output the coefficient value corresponding to the $y$ term in the recovered $\dot{x}$ equation (specifically, the entry in the sparse coefficient vector for $\dot{x}$ that multiplies the $y$ term, representing the coefficient of $y$ or $(y-x)$ expansion depending on basis formulation).

## Assumptions

- The sparse regression threshold parameter used in sequential thresholded least-squares is set to a standard default value (e.g., $\lambda = 0.1$) since the paper's main text refers to the algorithm structure without explicitly listing the exact threshold scalar for this specific run.