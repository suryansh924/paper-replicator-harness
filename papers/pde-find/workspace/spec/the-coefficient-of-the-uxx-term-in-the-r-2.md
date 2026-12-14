## Equations / algorithm
1. Consider the Schrödinger equation from Table I (quantum harmonic oscillator): 
   $$i u_t + \frac{1}{2} u_{xx} - \frac{x^2}{2} u = 0$$
   which can be rearranged in terms of the time derivative as:
   $$u_t = i \left( \frac{1}{2} u_{xx} - \frac{x^2}{2} u \right) = -\frac{i}{2} u_{xx} + \frac{i x^2}{2} u$$
   Following the library construction for the Schrödinger equation described in the text (using $Q$ to incorporate the known potential $x^2$), the library $\Theta(U, Q)$ includes candidate terms such as $u_{xx}$ and $x^2 u$.
2. Compute spatial and temporal data on the grid specified in Table I: spatial domain $x \in [-7.5, 7.5]$ with $n = 512$ spatial points, and temporal domain $t \in [0, 10]$ with $m = 401$ time points (no-noise condition).
3. Compute numerical derivatives using polynomial interpolation across spatial points. Construct the data matrix $\Theta(U, Q)$ and target vector $U_t$.
4. Solve the sparse regression problem using Sequential Threshold Ridge Regression (STRidge, Algorithm 1):
   $$\hat{\xi} = \arg\min_{\xi} \|\Theta(U, Q)\xi - U_t\|_2^2 + \lambda \|\xi\|_2^2$$
   followed by hard thresholding with tolerance $\text{tol}$ and iterative refinement using the selection criterion:
   $$\hat{\xi} = \arg\min_{\xi} \|\Theta(U, Q)\xi - U_t\|_2^2 + \kappa(\Theta(U, Q)) \|\xi\|_0$$

## Build order
1. **Grid and Initial Condition Setup**: Initialize the spatio-temporal grid with $x \in [-7.5, 7.5]$, $n = 512$, $t \in [0, 10]$, and $m = 401$. Generate or load the Schrödinger equation space-time data snapshot matrix $U \in \mathbb{C}^{mn}$. Depends on nothing.
2. **Derivative and Library Construction**: Compute numerical derivatives of $U$ using polynomial interpolation. Construct the candidate library $\Theta(U, Q)$ containing derivative terms (e.g., $u_{xx}$) and potential terms (e.g., $x^2 u$). Depends on step 1.
3. **STRidge Sparse Regression Solver**: Implement Algorithm 1 (STRidge) with ridge regression, coefficient thresholding, and iteration over tolerances to minimize the sparse objective function with $\kappa(\Theta)$ condition-number penalty. Depends on step 2.
4. **Target Extraction**: Execute the complete PDE-FIND pipeline on the noiseless Schrödinger dataset and write out the resulting recovered coefficient of the $u_{xx}$ term (or the corresponding term matching the equation scaling) as `candidate_result`. Depends on step 3.

## Assumptions
- The differentiation method uses standard polynomial interpolation across local spatial stencil points as stated in the text, assuming a default stencil width (e.g., 5 or 7 points) since the exact polynomial degree and stencil size are delegated to supplementary materials.