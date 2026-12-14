## Equations / algorithm

1. **Continuous-Time Burgers' Equation Setup**:
   Consider the 1D Burgers' equation on $x \in [-1, 1]$ and $t \in [0, 1]$:
   $$u_t + u u_x - \frac{0.01}{\pi} u_{xx} = 0$$
   subject to initial condition $u(0, x) = -\sin(\pi x)$ and Dirichlet boundary conditions $u(t, -1) = u(t, 1) = 0$.

2. **Physics-Informed Neural Network (PINN) Definition**:
   Define the residual function via automatic differentiation:
   $$f(t, x) := u_t + u u_x - \frac{0.01}{\pi} u_{xx}$$
   where $u(t, x)$ is parameterized by a feedforward neural network with 9 layers (7 hidden layers, 1 input layer, 1 output layer), each hidden layer containing 20 neurons and utilizing the hyperbolic tangent activation function ($\tanh$).

3. **Loss Function**:
   The total loss is the sum of mean squared errors for initial/boundary data and collocation points:
   $$MSE = MSE_u + MSE_f$$
   where:
   $$MSE_u = \frac{1}{N_u} \sum_{i=1}^{N_u} |u(t_u^i, x_u^i) - u^i|^2$$
   $$MSE_f = \frac{1}{N_f} \sum_{i=1}^{N_f} |f(t_f^i, x_f^i)|^2$$
   with $N_u = 100$ randomly distributed initial and boundary training data points, and $N_f = 10,000$ collocation points generated using a Latin Hypercube Sampling strategy.

4. **Training Schedule**:
   - **Warm-start phase**: Optimize the network weights and biases using the Adam optimizer for 5,000 steps with a learning rate of $10^{-3}$ to escape initial saddle/plateau regions.
   - **Second-order optimization phase**: Minimize the total loss function using full-batch L-BFGS-B (using SciPy's `minimize` with `method='L-BFGS-B'` or equivalent TensorFlow optimizer wrapper), configured with `maxiter = 50000`, `maxfun = 50000`, `ftol = 1.0 * np.finfo(float).eps`, and `gtol = 1e-8`, running repeated iterations until convergence.

5. **Evaluation Metric**:
   The prediction error is measured using the relative $L_2$-norm over a high-resolution reference grid (or Monte Carlo evaluation points):
   $$\text{Error} = \frac{\sqrt{\sum_{j} (u_{\text{exact}}(t_j, x_j) - u_{\text{pred}}(t_j, x_j))^2}}{\sqrt{\sum_{j} (u_{\text{exact}}(t_j, x_j))^2}}$$

## Build order

1. **Data Generation Module**: Implement the analytical or high-resolution reference solution generator for Burgers' equation to supply exact evaluation values and initial/boundary data sub-samples. Depends on nothing.
2. **Collocation Point Sampler**: Implement a Latin Hypercube Sampling (LHS) routine to generate $N_f = 10,000$ collocation points inside $[-1, 1] \times [0, 1]$. Depends on Step 1.
3. **Neural Network Architecture**: Construct a 9-layer feedforward neural network (20 neurons per hidden layer, $\tanh$ activation) taking $(t, x)$ as input and outputting $u(t, x)$. Depends on nothing.
4. **Automatic Differentiation Residual Graph**: Construct the symbolic or tape-based derivative graph for $f(t, x) = u_t + u u_x - \frac{0.01}{\pi} u_{xx}$ using framework gradient utilities. Depends on Step 3.
5. **Loss Function Module**: Implement the composite loss function $MSE = MSE_u + MSE_f$ combining the 100 boundary/initial data points and 10,000 collocation points. Depends on Steps 2 and 4.
6. **Optimizer and Training Loop**: Implement the two-stage training schedule (Adam warm-start followed by full-batch L-BFGS optimization to convergence). Depends on Step 5.
7. **Final Evaluation and Output**: Evaluate the trained neural network on the spatio-temporal evaluation grid, compute the relative $L_2$-norm error against the exact solution, and write out this single scalar value as `candidate_result`.

## Assumptions

- A first-order Adam warm-start phase (5,000 steps at learning rate $10^{-3}$) is utilized prior to L-BFGS optimization to stabilize the training of deep $\tanh$ networks on stiff PDE residual losses, since the paper specifies L-BFGS without detailing initialization handling.
- The exact $N_u = 100$ initial and boundary training data points and $N_f = 10,000$ LHS collocation points are instantiated using a fixed random seed (e.g., seed 0) to ensure reproducibility.