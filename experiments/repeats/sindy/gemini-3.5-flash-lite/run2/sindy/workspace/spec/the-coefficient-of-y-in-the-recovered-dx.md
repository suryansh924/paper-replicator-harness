## Equations / algorithm
1. **State and Derivative Data**: Load state measurements $X$ and numerical/noisy derivatives $\dot{X}$ from `data.csv`. The columns of $X$ correspond to state variables $(x, y, z)$ sampled at times $t_1, t_2, \dots, t_m$.
2. **Library Construction**: Construct the library of candidate nonlinear functions $\Theta(X)$ up to fifth-order polynomials in the state variables $(x, y, z)$. The library includes:
   $$\Theta(X) = \begin{bmatrix} x(t) & y(t) & z(t) & x(t)^2 & x(t)y(t) & \dots & z(t)^5 \end{bmatrix}$$
3. **Sparse Regression via Sequential Thresholded Least-Squares**: Solve the sparse regression problem for the coefficient matrix $\Xi$: 
   $$\dot{X} = \Theta(X)\Xi$$
   Each column $\xi_k$ of $\Xi$ corresponds to the governing equation for the $k$-th state derivative: $\dot{x}_k = f_k(x) = \Theta(x^T)\xi_k$.
4. **Target Extraction**: Extract the coefficient corresponding to the $y$ term in the first row equation ($\dot{x}_1 = \dot{x}$), which represents the coefficient of $y$ in the recovered $\text{d}x/\text{dt}$ equation (corresponding to the canonical parameter $\sigma$).

## Build order
1. Load `data.csv` to obtain the time-series matrices $X$ (containing columns $x, y, z$) and $\dot{X}$ (containing columns $\dot{x}, \dot{y}, \dot{z}$). Depending on the implementation pipeline, apply total variation regularization (or total variation derivative filtering) if derivative smoothing is required.
2. Construct the library matrix $\Theta(X)$ by evaluating polynomial basis functions up to fifth order on the columns of $X$, exactly matching the columns described in the text: constant, linear, quadratic ($x^2, xy, y^2$, etc.), up to fifth-order polynomial terms.
3. Solve the sparse regression problem $\dot{X} = \Theta(X)\Xi$ using sequential thresholded least-squares (or LASSO) to determine the coefficient matrix $\Xi = \begin{bmatrix} \xi_1 & \xi_2 & \xi_3 \end{bmatrix}$.
4. Write out as `candidate_result` the scalar value corresponding to the coefficient of the linear term $y$ in the first column vector $\xi_1$ (representing the active term multiplier for $y$ in the $\dot{x}$ equation).

## Assumptions
- It is assumed that sequential thresholded least-squares is used with a default sparsification threshold (e.g., $\lambda = 0.1$) standard to the SINDy algorithm implementation provided by the authors, as the paper's main text mentions sequential thresholded least-squares (Code 1 in SI Appendix) without explicitly writing out the exact hyperparameter sweep thresholds in the primary text.