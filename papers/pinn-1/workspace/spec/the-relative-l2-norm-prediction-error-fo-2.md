## Equations / algorithm

1. Governing Partial Differential Equation:
   The one-dimensional nonlinear Schrödinger equation with periodic boundary conditions is given by:
   $$i h_t + 0.5 h_{xx} + |h|^2 h = 0, \quad x \in [-5, 5], \quad t \in [0, \pi/2]$$
   with initial condition:
   $$h(0, x) = 2 \text{sech}(x)$$
   and periodic boundary conditions:
   $$h(t, -5) = h(t, 5), \quad h_x(t, -5) = h_x(t, 5)$$
   where $h(t, x)$ is a complex-valued solution, $h = u + iv$ ($u$ is the real part, $v$ is the imaginary part).

2. Physics-Informed Neural Network (PINN) Definition:
   Define the residual function $f(t, x)$ as:
   $$f := i h_t + 0.5 h_{xx} + |h|^2 h$$
   Using a multi-output neural network prior for $h(t, x) = [u(t, x), v(t, x)]^T$, automatic differentiation is used to construct the complex-valued PINN residual $f(t, x)$.

3. Loss Function Components:
   $$\text{MSE} = \text{MSE}_0 + \text{MSE}_b + \text{MSE}_f$$
   $$\text{MSE}_0 = \frac{1}{N_0} \sum_{i=1}^{N_0} |h(0, x_0^i) - h_0^i|^2$$
   $$\text{MSE}_b = \frac{1}{N_b} \sum_{i=1}^{N_b} \left( |h^i(t_b^i, -5) - h^i(t_b^i, 5)|^2 + |h_x^i(t_b^i, -5) - h_x^i(t_b^i, 5)|^2 \right)$$
   $$\text{MSE}_f = \frac{1}{N_f} \sum_{i=1}^{N_f} |f(t_f^i, x_f^i)|^2$$

4. Hyperparameters & Architecture:
   - Initial training data count: $N_0 = 50$ randomly sampled points on $h(0, x)$.
   - Boundary collocation points count: $N_b = 50$ randomly sampled points on $t \in [0, \pi/2]$.
   - Interior collocation points count: $N_f = 20000$ randomly sampled points generated using Latin Hypercube Sampling (LHS).
   - Neural network architecture: 5 hidden layers with 100 neurons per layer and hyperbolic tangent ($\tanh$) activation function.
   - Optimization schedule: First-order warm-start using Adam optimizer (e.g., 5000 steps at learning rate $1e-3$) followed by full-batch L-BFGS optimization to convergence (running until gradient tolerance reaches machine precision or change in loss plateaus).

5. Evaluation Metric:
   Relative $L_2$-norm prediction error between the predicted solution $\hat{h}(t,x)$ and high-resolution reference solution $h(t,x)$ over the spatio-temporal test grid:
   $$\text{Error} = \frac{\sum_{j} |h(t_j, x_j) - \hat{h}(t_j, x_j)|^2}{\sum_{j} |h(t_j, x_j)|^2}^{1/2} = 0.00197$$

## Build order

1. **High-Resolution Reference Data Generation**: Implement the Chebfun/Fourier spectral solver for the nonlinear Schrödinger equation with $256$ Fourier modes and RK4 temporal integration ($\Delta t = \frac{\pi}{2} \times 10^{-6}$) to generate the ground-truth spatio-temporal test grid. (Depends on nothing).
2. **Sampling Datasets**: Implement Latin Hypercube Sampling (LHS) to generate the spatial initial points $N_0 = 50$, boundary collocation points $N_b = 50$, and interior collocation points $N_f = 20000$. (Depends on Step 1).
3. **Neural Network Construction**: Build a 5-layer feedforward neural network with 100 neurons per layer and $\tanh$ activation taking inputs $(t, x)$ and outputting $[u(t, x), v(t, x)]$. (Depends on nothing).
4. **Automatic Differentiation & Loss Function**: Implement the symbolic derivatives using automatic differentiation to construct $f(t, x)$ and compute $\text{MSE}_0$, $\text{MSE}_b$, and $\text{MSE}_f$. (Depends on Step 3).
5. **Optimization Routine**: Implement the two-stage optimizer (Adam warm-start followed by L-BFGS to convergence) to minimize $\text{MSE}$. (Depends on Step 2 and Step 4).
6. **Relative $L_2$ Error Calculation**: Compute the predicted solution across the test grid and evaluate the relative $L_2$-norm error against the reference data from Step 1, verifying the target value of $0.00197$. (Depends on Step 1 and Step 5).

## Assumptions

- An initial Adam warm-start phase (5,000 steps at learning rate $1e-3$) is used prior to L-BFGS optimization to avoid poor local minima in the stiff PDE residual landscape.