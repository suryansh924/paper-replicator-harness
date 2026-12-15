## Equations / algorithm

1. **System Definition (Task 2: Ideal Pendulum)**:
   The system is a frictionless pendulum with Hamiltonian:
   $$H = 2mgl(1 - \cos q) + \frac{l^2 p^2}{2m}$$
   Parameters: set $m = l = 1$ and $g = 3$. Initial coordinates $(q, p)$ are sampled with total energies in the range $[1.3, 2.3]$.
   Training and test sets consist of 25 trajectories each, with 30 observations per trajectory, and Gaussian noise with standard deviation $\sigma^2 = 0.1$ added to every data point.

2. **Baseline Model Architecture & Training**:
   - Fully connected neural network taking input $(q, p)$ and directly predicting the time derivatives $(\frac{\partial q}{\partial t}, \frac{\partial p}{\partial t})$.
   - Architecture: 3 layers, 200 hidden units per layer, with $\tanh$ activations.
   - Optimizer: Adam with learning rate $10^{-3}$, weight decay $10^{-4}$. Batch size equals the total number of training examples (full batch). Trained for 2000 gradient steps.

3. **Energy Metric Evaluation**:
   - To determine the energy metric, integrate the model's dynamics according to Equation 1 (or equivalently using the learned derivative vector field) starting from a random test point, using the fourth-order Runge-Kutta integrator in `scipy.integrate.solve_ivp` with an error tolerance set to $10^{-9}$.
   - Compute the Mean Squared Error (MSE) between the predicted trajectory's total energy (or state trajectory divergence from ground truth as specified in the text/metric definition) over the integration horizon.
   - Multiply the resulting baseline energy metric value by $10^3$ as per Table 1 scaling convention.

## Build order

1. **Data Generation Module**: Implement the ideal pendulum trajectory generator using $m=l=1, g=3$, sampling initial coordinates for total energy in $[1.3, 2.3]$, integrating via RK4 to create 25 training and 25 test trajectories of 30 observations each, and adding Gaussian noise with $\sigma^2 = 0.1$.
2. **Baseline Neural Network Module**: Construct the 3-layer fully-connected neural network with 200 hidden units and $\tanh$ activations taking $(q, p)$ and outputting $(\frac{\partial q}{\partial t}, \frac{\partial p}{\partial t})$ directly.
3. **Training Routine**: Implement the full-batch training loop using Adam optimizer with learning rate $10^{-3}$, weight decay $10^{-4}$, and 2000 gradient steps.
4. **Integration & Evaluation Pipeline**: Implement trajectory integration using `scipy.integrate.solve_ivp` with RK4 and tolerance $10^{-9}$ starting from test set random points, compute the MSE energy metric comparing predicted dynamics/energy against ground truth, and multiply by $10^3$.
5. **Final Output Production**: Write out the resulting single scalar value (the baseline energy metric for Task 2 multiplied by $10^3$) as `candidate_result`.

## Assumptions

- Random seed for data generation and weight initialization is set to a default (e.g., `0`) since the paper does not specify a seed.