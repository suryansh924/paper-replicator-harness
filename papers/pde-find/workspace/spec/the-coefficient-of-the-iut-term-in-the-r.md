## Equations / algorithm
The Schrödinger equation system analyzed is given in Table I as:
$$i u_t + \frac{1}{2} u_{xx} - \frac{x^2}{2} u = 0$$
which can be rewritten in standard PDE-FIND regression form as:
$$u_t = \frac{i}{2} u_{xx} - \frac{ix^2}{2} u$$

The candidate library $\Theta(U, Q)$ includes linear and nonlinear terms, specifically spatial derivatives up to appropriate order and potential terms like $x^2 u$. The target coefficient of the $i u_t$ term (or equivalently scaled representation of $u_t$) recovered by the sparse regression algorithm STRidge is expected to be $1.0$.

Algorithm steps (STRidge):
1. Construct the data matrix $U \in \mathbb{C}^{m \times n}$ over spatial domain $x \in [-7.5, 7.5]$ with $n=512$ points, and time domain $t \in [0, 10]$ with $m=401$ points.
2. Compute numerical derivatives (e.g., via polynomial interpolation or finite differences) to build the library $\Theta$ and target vector $U_t$.
3. Solve the sequential threshold ridge regression optimization:
$$\hat{\xi} = \arg\min_{\xi} \| \Theta(U, Q)\xi - U_t \|_2^2 + \lambda \|\xi\|_2^2$$
with hard thresholding applied iteratively to coefficients below a chosen tolerance $\text{tol}$.

## Build order
1. Generate the space-time grid: $x \in [-7.5, 7.5]$ ($n=512$), $t \in [0, 10]$ ($m=401$), and generate or load the Schrödinger equation dataset.
2. Implement numerical differentiation routines using polynomial interpolation to compute $u_t$ and spatial derivatives ($u_{xx}$, etc.) across the grid.
3. Construct the candidate library matrix $\Theta(U, Q)$ incorporating the potential term $-\frac{x^2}{2}u$ and derivative terms.
4. Implement the STRidge algorithm (Algorithm 1) featuring ridge regression and iterative hard thresholding with parameters $\lambda$ and $\text{tol}$.
5. Execute the sparse regression pipeline on the constructed library and derivative vector to identify active terms and their coefficients.
6. Write out as `candidate_result` the recovered coefficient of the $i u_t$ term (normalized to $1.0$).