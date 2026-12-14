## Equations / algorithm

1. **Governing Equation (Nonlinear Schr\u00f6dinger Equation):**
   Consider the 1D nonlinear Schr\u00f6dinger equation for a complex-valued solution $h(t, x) = u(t, x) + i v(t, x)$ on $x \in [-5, 5]$ and $t \in [0, \pi/2]$:
   $$ i h_t + 0.5 h_{xx} + |h|^2 h = 0 $$
   With initial condition:
   $$ h(0, x) = 2 \text{sech}(x) $$
   And periodic boundary conditions:
   $$ h(t, -5) = h(t, 5), \quad h_x(t, -5) = h_x(t, 5) $$

2. **Physics-Informed Neural Network (PINN) Formulation:**
   Define the residual function $f(t, x)$ corresponding to the Schr\u00f6dinger equation:
   $$ f := i h_t + 0.5 h_{xx} + |h|^2 h $$
   We represent the latent function $h(t, x)$ using a multi-output deep neural network with inputs $(t, x)$ and outputs $[u(t, x), v(t, x)]$.

3. **Neural Network Architecture:**
   - Layers: 5 layers total (hidden layers + output layer, specifically 3 hidden layers plus input/output infrastructure as standard in these implementations, or 5 hidden layers as noted in text; let's follow the specific text description: 5-layer deep neural network with 100 neurons per layer).
   - Activation function: Hyperbolic tangent ($\tanh$).
   - Outputs: Real part $u(t, x)$ and imaginary part $v(t, x)$.

4. **Loss Function:**
   $$ \text{MSE} = \text{MSE}_0 + \text{MSE}_b + \text{MSE}_f $$
   Where:
   - Initial data loss ($N_0 = 50$ points at $t = 0$):
     $$ \text{MSE}_0 = \frac{1}{N_0} \sum_{i=1}^{N_0} |h(0, x_0^i) - h_0^i|^2 $$
   - Boundary condition loss ($N_b = 50$ collocation points on $x = \pm 5$):
     $$ \text{MSE}_b = \frac{1}{N_b} \sum_{i=1}^{N_b} \left( |h(t_b^i, -5) - h(t_b^i, 5)|^2 + |h_x(t_b^i, -5) - h_x(t_b^i, 5)|^2 \right) $$
   - PDE residual loss ($N_f = 20000$ collocation points inside the domain generated via Latin Hypercube Sampling):
     $$ \text{MSE}_f = \frac{1}{N_f} \sum_{i=1}^{N_f} |f(t_f^i, x_f^i)|^2 $$

5. **Optimization Schedule:**
   - Optimizer: L-BFGS-B (full-batch quasi-Newton optimization).
   - Warm-start phase: 5,000 steps of Adam optimizer with a learning rate of $1e-3$ to escape initial saddle points and plateaus.
   - Second-order phase: L-BFGS-B optimizer iterated to convergence (with `maxiter = 50000`, `maxfun = 50000`, `ftol = 1e-11`, `gtol = 1e-11`, using repeated `.step()` calls if necessary until convergence criteria are met).

## Build order

1. **Data Generation Module:** Implement the high-resolution spectral Fourier numerical solver (or load reference data generated via Chebfun with 256 Fourier modes and fourth-order explicit Runge-Kutta with $\Delta t = \pi/2 \cdot 10^{-6}$) to supply the exact solution and extract the exact initial condition $h(0, x) = 2 \text{sech}(x)$. Depends on: none.
2. **Collocation Point Sampler:** Implement a Latin Hypercube Sampling (LHS) routine to generate $N_0 = 50$ initial points at $t=0$, $N_b = 50$ boundary points along $t \in [0, \pi/2]$ at $x=\pm 5$, and $N_f = 20000$ interior collocation points in $[0, \pi/2] \times [-5, 5]$. Depends on: step 1.
3. **Neural Network Architecture:** Build the 5-layer feedforward neural network with 100 neurons per layer and $\tanh$ activations taking $(t, x)$ and returning $(u, v)$, along with automatic differentiation wrappers to compute first and second derivatives ($h_t$, $h_{xx}$). Depends on: step 2.
4. **Loss Function Module:** Implement the composite loss function $\text{MSE} = \text{MSE}_0 + \text{MSE}_b + \text{MSE}_f$ combining initial data, periodic boundary conditions, and PDE residuals. Depends on: step 3.
5. **Optimizer & Training Script:** Implement the two-stage training procedure (Adam warm-start followed by L-BFGS-B optimization to convergence). Depends on: step 4.
6. **Evaluation & Metric Computation:** Evaluate the trained neural network on a dense test grid covering the spatial-temporal domain, compute the predicted magnitude $|h(t, x)| = \sqrt{u^2(t, x) + v^2(t, x)}$, and compute the relative L2-norm prediction error against the exact test solution. Write out this final relative L2 error scalar as `candidate_result`.

## Assumptions

- A warm-start phase using Adam for 5,000 steps at learning rate $1e-3$ prior to L-BFGS optimization is assumed to stabilize the ill-conditioned physics-informed loss landscape and is standard practice for PINNs.
- The exact Latin Hypercube Sampling seed is unstated, so a standard pseudo-random LHS implementation with a fixed default random seed (e.g., seed 0) is assumed for reproducibility of the 20,000 collocation points and 50 training/boundary points.
- Test evaluation is performed on a uniform reference grid (e.g., $256 \times 200$ spatial-temporal mesh) matching the high-resolution spectral solver output to compute the relative L2-norm error.