## Equations / algorithm

To reproduce the discrete-time physics-informed neural network model for the Allen-Cahn equation with $N_n = 200$, $q = 100$ stages, and $\Delta t = 0.8$, yielding a relative $L_2$-norm prediction error of $0.00699$:

1. **Governing Equation & Domain**: The Allen-Cahn equation is given by:
   $$u_t - 0.0001 u_{xx} + 5u^3 - 5u = 0, \quad x \in [-1, 1], \quad t \in [0, 1]$$
   with periodic boundary conditions $u(t, -1) = u(t, 1)$ and $u_x(t, -1) = u_x(t, 1)$.

2. **High-Resolution Reference Data**: Generate initial condition $u(0, x) = x^2 \cos(\pi x)$ and integrate up to $t = 1.0$ using a spectral Fourier discretization with 512 modes and an explicit 4th-order Runge-Kutta temporal integrator with time-step $\Delta t = 10^{-5}$.

3. **Discrete-Time Formulation (Runge-Kutta Stages)**:
   Given a time step $\Delta t = 0.8$ from $t_n = 0.1$ to $t_{n+1} = 0.9$, define intermediate stages via an implicit Runge-Kutta scheme with $q = 100$ stages. The residuals are defined as:
   $$u_i^n := u^{n+c_i} + \Delta t \sum_{j=1}^q a_{ij} \mathcal{N}[u^{n+c_j}], \quad i = 1, \ldots, q$$
   $$u_{q+1}^n := u^{n+1} + \Delta t \sum_{j=1}^q b_j \mathcal{N}[u^{n+c_j}]$$
   where the nonlinear operator for the Allen-Cahn equation evaluated at stage $c_j$ is:
   $$\mathcal{N}[u^{n+c_j}] = -0.0001 u_{xx}^{n+c_j} + 5(u^{n+c_j})^3 - 5u^{n+c_j}$$

4. **Neural Network Architecture**: 
   - Multi-output neural network taking $x$ as input and outputting $q+1$ quantities: $[u^{n+c_1}(x), \ldots, u^{n+c_q}(x), u^{n+1}(x)]$.
   - Architecture: 4 hidden layers with 200 neurons per layer, utilizing $\tanh$ activation functions.

5. **Loss Function (Sum of Squared Errors)**:
   $$\text{SSE} = \text{SSE}_n + \text{SSE}_b$$
   where:
   $$\text{SSE}_n = \sum_{j=1}^{q+1} \sum_{i=1}^{N_n} |u_j^n(x^{n,i}) - u^{n,i}|^2$$
   $$\text{SSE}_b = \sum_{i=1}^q \left( |u^{n+c_i}(-1) - u^{n+c_i}(1)|^2 + |u_x^{n+c_i}(-1) - u_x^{n+c_i}(1)|^2 \right) + |u^{n+1}(-1) - u^{n+1}(1)|^2 + |u_x^{n+1}(-1) - u_x^{n+1}(1)|^2$$
   Here, $N_n = 200$ initial data points are randomly sub-sampled from the exact reference solution at $t = 0.1$.

6. **Optimization Schedule**: 
   - Warm-start phase: 5,000 steps of Adam optimizer with learning rate $1.0 \times 10^{-3}$.
   - Convergence phase: Full-batch L-BFGS-B optimizer iterated to convergence (max iterations 50,000, function tolerance $1.0 \times 10^{-16}$, gradient tolerance $1.0 \times 10^{-16}$). RK Butcher tableau coefficients ($a_{ij}, b_j, c_j$) corresponding to $q$-stage Gauss-Legendre quadrature rules.

7. **Evaluation**: Compute the relative $L_2$-norm error between the predicted $u^{n+1}(x)$ and the exact reference solution at $t = 0.9$ over a dense spatial grid.

## Build order
1. **Reference Data Pipeline**: Implement the spectral/finite-difference solver (or load precomputed data matching Chebfun with 512 Fourier modes and $\Delta t = 10^{-5}$) to generate exact snapshots at $t = 0.1$ and $t = 0.9$. Depends on nothing.
2. **Collocation & Training Data Sampling**: Implement random sub-sampling to extract $N_n = 200$ points from the exact solution at $t = 0.1$. Depends on Step 1.
3. **Implicit Runge-Kutta Weights**: Compute or load the Gauss-Legendre Butcher tableau coefficients ($a_{ij}, b_j, c_j$) for $q = 100$ stages. Depends on nothing.
4. **Neural Network Architecture**: Construct the 4-layer feedforward neural network with 200 neurons per layer and $q+1 = 101$ output dimensions using automatic differentiation (PyTorch/TensorFlow). Depends on Step 3.
5. **Loss Function**: Implement $\text{SSE}_n$ and periodic boundary residual $\text{SSE}_b$ incorporating automatic differentiation for spatial derivatives ($u_x, u_{xx}$). Depends on Step 2 and Step 4.
6. **Optimizer & Training Routine**: Implement the two-phase training loop (Adam warm-start followed by L-BFGS-B to convergence). Depends on Step 5.
7. **Error Evaluation**: Implement relative $L_2$-norm error metric calculation between the model prediction at $t = 0.9$ and the reference solution. Depends on Step 1 and Step 6.

## Assumptions
- The paper omits explicit Butcher tableau generation routines for $q=100$ Gauss-Legendre Runge-Kutta methods; it is assumed standard Gauss-Legendre nodes and weights are generated via orthogonal polynomials (Legendre roots).
- The paper does not state the exact optimization algorithm settings (e.g., Adam warm-start steps or L-BFGS parameters); it is assumed a standard warm-start of 5,000 Adam iterations followed by L-BFGS-B to convergence is used to navigate the stiff loss landscape of high-stage PINNs.