## Equations / algorithm

1. **Task 3: Real Pendulum Data & Model Architecture**
   - Data source: Schmidt & Lipson dataset consisting of a single trajectory of position and momentum readings from a real pendulum.
   - Train/test split: The first 4/5 of the trajectory is used for training, and the last 1/5 is used for evaluation.
   - Neural Network: A fully-connected neural network parameterizing the Hamiltonian $H_\theta(q, p)$ with 3 layers, 200 hidden units per layer, and $\tanh$ activation functions.

2. **Training Procedure (HNN)**:
   - Optimizer: Adam optimizer with a learning rate of $10^{-3}$.
   - Weight decay: $10^{-4}$ (as specified in Appendix A for the first three tasks).
   - Loss function: Mean squared error over the symplectic gradient components (Equation 3):
     $$\mathcal{L}_{HNN} = \left\| \frac{\partial H_\theta}{\partial p} - \frac{\partial q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_\theta}{\partial q} + \frac{\partial p}{\partial t} \right\|_2^2$$
   - Batch size: Set to the total number of training examples (full batch).
   - Training duration: 2000 gradient steps.

3. **Energy Metric Evaluation**:
   - To determine the energy metric (mean squared error between true and predicted total energies over integrated dynamics), integrate the model starting from a random test point using `scipy.integrate.solve_ivp` with the fourth-order Runge-Kutta integrator (`RK45` or standard RK4) and set the error tolerance `atol=10^-9`, `rtol=10^-9`.
   - The final metric reported in Table 1 for Task 3 (Real pendulum) HNN energy is scaled by multiplying by $10^3$.

## Build order

1. Load and partition the Schmidt & Lipson real pendulum dataset, allocating the first 4/5 for training and the last 1/5 for testing.
2. Instantiate the 3-layer fully-connected neural network ($H_\theta$) with 200 hidden units and $\tanh$ activations to model the scalar Hamiltonian.
3. Implement the HNN loss function computing automatic differentiation gradients of $H_\theta$ with respect to inputs $q$ and $p$ to match time derivatives $\partial q / \partial t$ and $\partial p / \partial t$.
4. Train the HNN using the Adam optimizer (learning rate $10^{-3}$, weight decay $10^{-4}$) with full-batch updates for 2000 gradient steps.
5. Implement trajectory integration using `scipy.integrate.solve_ivp` with a fourth-order Runge-Kutta method and tolerance $10^{-9}$ starting from a random test point.
6. Compute the mean squared error (MSE) between the true total energies and the predicted total energies along the integrated trajectory, and multiply the resulting scalar value by $10^3$ to write out as `candidate_result`.

## Assumptions

- The random test point used to initiate the integration for the energy metric uses a fixed random seed or a standardized selection protocol from the test set evaluation loop.