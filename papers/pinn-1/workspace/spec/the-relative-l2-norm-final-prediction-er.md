## Equations / algorithm
1. **Target Problem & Domain**: Burgers' equation in 1D, $u_t + u u_x - (0.01/\pi) u_{xx} = 0$ on spatial domain $x \in [-1, 1]$.
2. **Discrete Time Formulation (Runge-Kutta)**:
   Given a time step $\Delta t = 0.8$ from initial time $t^n = 0.1$ to final time $t^{n+1} = 0.9$, with $q = 500$ stages. The intermediate stage residuals are defined as:
   $$u_i^n := u^{n+c_i} + \Delta t \sum_{j=1}^q a_{ij} \mathcal{N}[u^{n+c_j}], \quad i = 1, \dots, q$$
   $$u_{q+1}^n := u^{n+1} + \Delta t \sum_{j=1}^q b_j \mathcal{N}[u^{n+c_j}]$$
   where the nonlinear operator for Burgers' equation is:
   $$\mathcal{N}[u^{n+c_j}] = u^{n+c_j} u_x^{n+c_j} - \frac{0.01}{\pi} u_{xx}^{n+c_j}$$
3. **Neural Network Architecture**:
   - Multi-output neural network taking $x$ as input and predicting $q+1$ outputs: $[u^{n+c_1}(x), \dots, u^{n+c_q}(x), u^{n+1}(x)]$.
   - Architecture: 4 hidden layers with 50 neurons per layer, using hyperbolic tangent ($\tanh$) activation functions.
4. **Loss Function**:
   - Initial/Internal Data Loss ($SSE_n$): $N_n = 250$ initial data points randomly sampled from the exact solution at $t = 0.1$:
     $$SSE_n = \sum_{j=1}^{q+1} \sum_{i=1}^{N_n} |u_j^n(x^{n,i}) - u^{n,i}|^2$$
   - Boundary Loss ($SSE_b$): Enforced at $x = -1$ and $x = 1$ for all stage solutions and the final time solution:
     $$SSE_b = \sum_{i=1}^q \left( |u^{n+c_i}(-1)|^2 + |u^{n+c_i}(1)|^2 \right) + |u^{n+1}(-1)|^2 + |u^{n+1}(1)|^2$$
     (Note: Dirichlet boundary conditions are zero on both boundaries for Burgers' equation).
     $$SSE = SSE_n + SSE_b$$
5. **Optimization Schedule**: 
   - Optimize the SSE loss using L-BFGS optimizer (full-batch quasi-Newton).
   - To overcome initialization plateaus in deep tanh networks, use a warm-start phase of 5,000 steps of Adam at learning rate $1e-3$, followed by L-BFGS iterated to convergence (max iterations $\ge 50000$ or gradient tolerance $\le 1e-8$).

## Build order
1. **Data Generation**: Implement the high-resolution numerical solver (or load reference data) for Burgers' equation to generate the exact solution and sample $N_n = 250$ initial points at $t = 0.1$. Depends on: none.
2. **Runge-Kutta & Butcher Tableau Setup**: Define the $q = 500$ stage implicit Runge-Kutta scheme (e.g., Radau or Gauss-Legendre collocation weights $a_{ij}, b_j, c_j$). Depends on: step 1.
3. **Neural Network Construction**: Build a multi-output feedforward neural network with 4 hidden layers, 50 neurons per layer, $\tanh$ activations, mapping $x \in [-1, 1]$ to $q+1 = 501$ outputs. Depends on: step 2.
4. **Physics-Informed Loss Function**: Implement automatic differentiation to compute spatial derivatives $u_x$ and $u_{xx}$ for each stage output, and assemble the composite $SSE = SSE_n + SSE_b$ loss. Depends on: step 3.
5. **Optimizer & Training Loop**: Set up the Adam warm-start followed by L-BFGS minimization of the SSE loss over the $N_n = 250$ collocation/data points and boundary points. Depends on: step 4.
6. **Evaluation**: Compute the predicted solution $u^{n+1}(x)$ at $t = 0.9$ and calculate the relative $L_2$ prediction error against the exact reference solution. Depends on: step 5.