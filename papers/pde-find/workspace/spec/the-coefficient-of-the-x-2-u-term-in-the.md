## Equations / algorithm

1. Consider the Schrödinger equation given in Table I:
   $$i u_t + \frac{1}{2} u_{xx} - \frac{x^2}{2} u = 0$$
   Dividing by $i$ yields the evolution equation in standard PDE-FIND form ($u_t = N(u, u_x, u_{xx}, \dots, x, \mu)$):
   $$u_t = \frac{i}{2} u_{xx} - \frac{ix^2}{2} u$$

2. **Data Collection & Grid Setup:**
   - Spatial domain: $x \in [-7.5, 7.5]$ with $n = 512$ grid points.
   - Temporal domain: $t \in [0, 10]$ with $m = 401$ time points.

3. **Library Construction ($\Theta$):**
   - Construct the library matrix $\Theta(U, Q)$ containing candidate linear and nonlinear terms, spatial derivatives, and potential/coordinate dependent terms (such as $x^2 u$, $u_{xx}$, etc.) evaluated across all spatio-temporal grid points.

4. **Numerical Differentiation:**
   - Compute derivatives using polynomial interpolation across spatial points to obtain $u_t$ and the spatial derivative columns of $\Theta$.

5. **Sequential Threshold Ridge Regression (STRidge):**
   - Solve the sparse regression problem using Algorithm 1 (STRidge):
     $$\hat{\xi} = \arg\min_{\xi} \| \Theta(U, Q) \xi - u_t \|_{2}^{2} + \kappa(\Theta) \| \xi \|_{0}$|
   - Iterate ridge regression and hard thresholding with tolerance $\text{tol}$ and regularization parameter $\lambda$ to select active terms and estimate their coefficients vector $\hat{\xi}$.

## Build order

1. **Grid and Spatiotemporal Data Generation:** Initialize the spatial grid $x$ of 512 points on $[-7.5, 7.5]$ and time vector $t$ of 401 points on $[0, 10]$, and simulate or load the Schrödinger system snapshots to form the complex data matrix $U \in \mathbb{C}^{mn}$.
2. **Library Matrix & Potential Construction:** Build the candidate library $\Theta(U, Q)$ including terms up to appropriate polynomial and derivative orders, explicitly incorporating the potential term $-\frac{x^2}{2}u$ (or its scaled equivalent in the library). Depends on Step 1.
3. **Derivative Estimation:** Compute $u_t$ and spatial derivatives using polynomial interpolation over the spatio-temporal grid data. Depends on Step 2.
4. **STRidge Sparse Regression:** Execute the STRidge algorithm (Algorithm 1) using the constructed library $\Theta$ and target derivative $u_t$ to determine the sparse coefficient vector $\hat{\xi}$. Depends on Step 3.
5. **Scalar Extraction:** Extract the numerical value corresponding to the coefficient of the $x^2 u$ term (or the corresponding library column representing $-\frac{i}{2}x^2 u$ scaled appropriately) from the recovered coefficient vector $\hat{\xi}$ as `candidate_result`.

## Assumptions

- **Noise-free Condition:** The target number is extracted from the clean (no noise) regression experiment detailed in Table I for the Schrödinger equation.
- **Library Inclusion:** The library $\Theta$ explicitly contains the correct functional candidate terms (including $u_{xx}$ and $x^2 u$) necessary for the sparse regression to recover the governing Schrödinger equation.