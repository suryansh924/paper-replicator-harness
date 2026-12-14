## Equations / algorithm

1. **Continuous-Time Burgers' Equation Setup**:
   Consider the 1D Burgers' equation on $x \in [-1, 1]$ and $t \in [0, 1]$:
   $$u_t + u u_x - \frac{0.01}{\pi} u_{xx} = 0$$
   subject to initial condition $u(0, x) = -\sin(\pi x)$ and boundary conditions $u(t, -1) = u(t, 1) = 0$.

2. **Physics-Informed Neural Network (PINN) Definition**:
   Define the residual function $f(t, x)$ using automatic differentiation:
   $$f(t, x) := u_t + u u_x - \frac{0.01}{\pi} u_{xx}$$
   where $u(t, x)$ is parameterized by a feedforward neural network with 9 layers (1 input layer of dimension 2, 7 hidden layers, 1 output layer of dimension 1), with 20 neurons per hidden layer and hyperbolic tangent ($\tanh$) activation function.

3. **Loss Function**:
   The total loss is defined as the sum of mean squared errors:
   $$\text{MSE} = \text{MSE}_u + \text{MSE}_f$$
   $$\text{MSE}_u = \frac{1}{N_u} \sum_{i=1}^{N_u} |u(t_u^i, x_u^i) - u^i|^2$$
   $$\text{MSE}_f = \frac{1}{N_f} \sum_{i=1}^{N_f} |f(t_f^i, x_f^i)|^2$$
   where $N_u = 100$ randomly distributed initial and boundary training data points, and $N_f = 10,000$ collocation points generated via Latin Hypercube Sampling (LHS) inside the domain $[-1, 1] \times [0, 1]$.

4. **Optimization Schedule**:
   - Phase 1 (Warm-start): Train the network parameters using the Adam optimizer for 10,000 steps with a learning rate of $10^{-3}$ to escape initial saddle points.
   - Phase 2 (Convergence): Optimize all 3,021 parameters to full convergence using the full-batch L-BFGS-B quasi-Newton optimizer (with `maxiter = 50000`, `maxfun = 50000`, `ftol = 1.0 * epsilon`, `g_tol = 1e-8`).

5. **Evaluation Metric**:
   Compute the prediction $u(t, x)$ on a high-resolution grid (or test set) against the analytical reference solution $u_{	ext{exact}}(t, x)$, and calculate the relative $L_2$-norm error:
   $$\text{Error} = \frac{\sum_{j} |u(t_j, x_j) - u_{\text{exact}}(t_j, x_j)|^2}{\sum_{j} |u_{\text{exact}}(t_j, x_j)|^2}^{\frac{1}{2}}$$

## Build order

1. **Exact Solution Generator**: Implement the analytical reference solution for Burgers' equation to supply ground truth values for validation and error computation. Depends on no prior modules.
2. **Training Data and Collocation Sampler**: Implement random sampling for $N_u = 100$ initial/boundary training points from the initial/boundary conditions and a Latin Hypercube Sampling (LHS) routine to generate $N_f = 10,000$ collocation points $(t_f, x_f) \in [0, 1] \times [-1, 1]$. Depends on Step 1.
3. **Neural Network Architecture & Autodiff Residuals**: Construct the 9-layer deep neural network (20 neurons/layer, $\tanh$ activation) representing $u(t, x)$, and build the symbolic/autodiff computational graph for $f(t, x) = u_t + u u_x - (0.01/\pi) u_{xx}$. Depends on Step 2.
4. **Loss Function and Optimizer Setup**: Implement the composite loss function $\text{MSE} = \text{MSE}_u + \text{MSE}_f$, configure the two-stage training schedule (Adam warm-start followed by L-BFGS-B optimization), and execute training on the parameter set. Depends on Step 3.
5. **Evaluation and Final Output**: Evaluate the trained neural network model on the evaluation grid, compute the relative $L_2$-norm error between the predicted solution and the exact analytical solution, and write out this single floating-point scalar value as `candidate_result`.

## Assumptions

- A first-order Adam warm-start phase of 10,000 steps at learning rate $10^{-3}$ is assumed to initialize the L-BFGS optimizer effectively, as second-order optimization on stiff PDE residuals through deep $\tanh$ networks requires conditioning off the initialization plateau.