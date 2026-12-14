## Equations / algorithm

1. **Continuous-Time Burgers' Equation Setup**:
   We consider the one-dimensional Burgers' equation with Dirichlet boundary conditions on the spatio-temporal domain $x \in [-1, 1]$ and $t \in [0, 1]$:
   $$u_t + u u_x - \frac{0.01}{\pi} u_{xx} = 0$$
   with initial condition $u(0, x) = -\sin(\pi x)$ and boundary conditions $u(t, -1) = u(t, 1) = 0$.

2. **Physics-Informed Neural Network (PINN) Definition**:
   - Let $u(t, x)$ be parameterized by a deep neural network with 9 layers (1 input layer, 7 hidden layers, and 1 output layer), where each hidden layer contains 20 neurons and uses the hyperbolic tangent ($\tanh$) activation function. Total parameters: 3021.
   - Define the residual function $f(t, x)$ using automatic differentiation:
     $$f(t, x) := u_t + u u_x - \frac{0.01}{\pi} u_{xx}$$ 
     where $u_t = \frac{\partial u}{\partial t}$, $u_x = \frac{\partial u}{\partial x}$, and $u_{xx} = \frac{\partial u_x}{\partial x}$.

3. **Loss Function**:
   The shared parameters of the neural network are optimized by minimizing the mean squared error loss:
   $$\text{MSE} = \text{MSE}_u + \text{MSE}_f$$
   where:
   $$\text{MSE}_u = \frac{1}{N_u} \sum_{i=1}^{N_u} |u(t_u^i, x_u^i) - u^i|^2$$
   $$\text{MSE}_f = \frac{1}{N_f} \sum_{i=1}^{N_f} |f(t_f^i, x_f^i)|^2$$
   - $N_u = 100$ randomly distributed initial and boundary training data points.
   - $N_f = 10,000$ collocation points generated using a Latin Hypercube Sampling strategy inside $[-1, 1] \times [0, 1]$.

4. **Optimization Schedule**:
   - **Warm-start phase**: Run 10,000 steps of the Adam optimizer with a learning rate of $10^{-3}$ to initialize weights and shift parameters off the initial plateau.
   - **Second-order phase**: Minimize the total loss function using the full-batch L-BFGS optimizer (`max_iter = 50,000`, `max_eval = 50,000`, tolerance gradients $1.0\times 10^{-8}$, tolerance change $1.0\times 10^{-16}$) iterated to complete convergence.

5. **Evaluation Metric**:
   The relative $L_2$-norm prediction error is computed against the high-resolution exact reference solution $u_{\text{exact}}(t, x)$ on a dense evaluation grid (e.g., $256 \times 100$ spatial-temporal grid):
   $$\text{Error} = \frac{\sqrt{\sum_{j} |u(t_j, x_j) - u_{\text{exact}}(t_j, x_j)|^2}}{\sqrt{\sum_{j} |u_{\text{exact}}(t_j, x_j)|^2}}$$

## Build order

1. **Data Generation Module**: Implement the exact analytical reference solution for Burgers' equation and generate the $N_u = 100$ initial/boundary training points and $N_f = 10,000$ collocation points using Latin Hypercube Sampling. Depends on no prior steps.
2. **Neural Network Architecture**: Construct the 9-layer feedforward neural network taking $(t, x)$ as inputs and outputting $u(t, x)$ using $\tanh$ activations, sizing layers to 20 neurons each. Depends on Step 1.
3. **Automatic Differentiation Residual Graph**: Build the symbolic/autodiff computational graph for $f(t, x) = u_t + u u_x - (0.01/\pi) u_{xx}$ using the network from Step 2. Depends on Step 2.
4. **Loss Function Formulation**: Implement the composite loss function $\text{MSE} = \text{MSE}_u + \text{MSE}_f$ combining data mismatch on the $100$ points and PDE residual penalties on the $10,000$ collocation points. Depends on Steps 1 and 3.
5. **Training Pipeline**: Execute the two-stage optimization procedure consisting of the Adam warm-start phase followed by full-batch L-BFGS optimization to convergence. Depends on Step 4.
6. **Evaluation and Output**: Evaluate the trained neural network on the full spatio-temporal evaluation grid, compute the relative $L_2$-norm error vector against the analytical solution, and write out the resulting scalar value representing the relative $L_2$-norm prediction error. Depends on Step 5.