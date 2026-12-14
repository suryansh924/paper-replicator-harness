## Equations / algorithm

1. **Governing PDE (Allen-Cahn Equation)**:
   $$u_t - 0.0001 u_{xx} + 5 u^3 - 5 u = 0, \quad x \in [-1, 1], \quad t \in [0, 1]$$
   with initial condition:
   $$u(0, x) = x^2 \cos(\pi x)$$
   and periodic boundary conditions:
   $$u(t, -1) = u(t, 1), \quad u_x(t, -1) = u_x(t, 1)$$

2. **Discrete-Time Runge-Kutta Formulation**:
   Using an implicit Runge-Kutta scheme with $q = 100$ stages and time step $\Delta t = 0.8$, starting from $t_n = 0.1$ to $t_{n+1} = 0.9$:
   $$u^n_i := u^{n+c_i} + \Delta t \sum_{j=1}^q a_{ij} \mathcal{N}[u^{n+c_j}], \quad i = 1, \dots, q$$
   $$u^n_{q+1} := u^{n+1} + \Delta t \sum_{j=1}^q b_j \mathcal{N}[u^{n+c_j}]$$
   where the nonlinear operator for the Allen-Cahn equation is:
   $$\mathcal{N}[u^{n+c_j}] = -0.0001 u^{n+c_j}_{xx} + 5 (u^{n+c_j})^3 - 5 u^{n+c_j}$$

3. **Neural Network Architecture & Loss Function**:
   - Multi-output neural network taking $x$ as input and outputting $q+1$ quantities: $\left[u^{n+c_1}(x), \dots, u^{n+c_q}(x), u^{n+1}(x)\right]$.
   - Architecture: 4 hidden layers with 200 neurons per layer, using hyperbolic tangent ($\tanh$) activation functions.
   - Loss function (SSE):
     $$SSE = SSE_n + SSE_b$$
     where:
     $$SSE_n = \sum_{j=1}^{q+1} \sum_{i=1}^{N_n} |u^n_j(x^{n,i}) - u^{n,i}|^2$$
     $$SSE_b = \sum_{i=1}^q \left(|u^{n+c_i}(-1) - u^{n+c_i}(1)|^2 + |u^{n+c_i}_x(-1) - u^{n+c_i}_x(1)|^2\right) + |u^{n+1}(-1) - u^{n+1}(1)|^2 + |u^{n+1}_x(-1) - u^{n+1}_x(1)|^2$$

4. **Optimization Schedule**:
   - Training data: $N_n = 200$ initial data points randomly sub-sampled from the exact solution at $t = 0.1$.
   - Optimization: Full-batch L-BFGS optimizer. To stabilize training for the stiff PDE residual through deep $\tanh$ networks, execute a warm-start phase of 5,000 steps of Adam at learning rate $1.0 \times 10^{-3}$, followed by L-BFGS iterated to convergence (max iterations $\ge 50000$ or gradient tolerance $\le 1.0 \times 10^{-8}$). Run multiple .step() evaluations until loss plateaus.

## Build order

1. **Data Generation Module**: Implement the high-resolution spectral solver (Chebfun with 512 Fourier modes and 4th-order explicit Runge-Kutta with $\Delta t = 10^{-5}$) to integrate the Allen-Cahn equation from $t=0$ to $t=1.0$ starting from $u(0,x) = x^2 \cos(\pi x)$. Extract $N_n = 200$ random spatial points at $t = 0.1$ as training data, and the exact solution at $t = 0.9$ as test data. Depends on: none.
2. **Runge-Kutta Butcher Tableaux**: Construct the implicit Runge-Kutta coefficients ($a_{ij}, b_j, c_j$) for $q = 100$ stages (e.g., Gauss-Legendre quadrature nodes and weights). Depends on: step 1.
3. **Neural Network & Automatic Differentiation**: Build the 4-layer, 200-neuron-per-layer feedforward neural network with $\tanh$ activation taking $x$ and outputting 101 channels. Use automatic differentiation to compute spatial derivatives $u_{xx}$ and $u_x$ for all stages. Depends on: step 2.
4. **Loss Function Module**: Implement $SSE_n$ and $SSE_b$ enforcing both the residual equations across the $q=100$ stages plus final time and the periodic boundary conditions ($u$ and $u_x$ matching at $x = -1$ and $x = 1$). Depends on: step 3.
5. **Optimization & Evaluation**: Train the network using the Adam warm-start schedule followed by L-BFGS optimization on the total SSE loss. After training, evaluate the predicted solution $u^{n+1}(x)$ at $t = 0.9$ against the high-resolution spectral test solution on a dense uniform grid in $x \in [-1, 1]$. Compute and output the final scalar `candidate_result`: the relative $L_2$-norm prediction error $\frac{\|u_{\text{exact}} - u_{\text{pred}}\|_2}{\|u_{\text{exact}}\|_2}$. Depends on: step 4.

## Assumptions

- An explicit Adam warm-start phase (5,000 steps at learning rate $1.0 \times 10^{-3}$) is assumed prior to L-BFGS optimization to overcome the initial plateau in the ill-conditioned PINN loss landscape for high-stage implicit Runge-Kutta schemes.