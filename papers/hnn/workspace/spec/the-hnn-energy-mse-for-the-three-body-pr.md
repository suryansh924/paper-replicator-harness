## Equations / algorithm
1. **Model Architecture**: A fully-connected neural network $H_\theta(q, p)$ with 3 layers, 200 hidden units per layer, and `tanh` activation functions, taking position $q$ and momentum $p$ as inputs and outputting a scalar energy-like quantity.
2. **HNN Loss Function**: To train the Hamiltonian Neural Network, compute the mean squared error loss between the partial derivatives of the neural network $H_\theta$ with respect to inputs and the target time derivatives:
   $$\mathcal{L}_{HNN} = \left\| \frac{\partial H_\theta}{\partial p} - \frac{\partial q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_\theta}{\partial q} + \frac{\partial p}{\partial t} \right\|_2^2$$
3. **Training Procedure**: Use the Adam optimizer with a learning rate of $10^{-3}$, a batch size equal to the total number of training examples, and train for 2000 gradient steps. Include weight decay of $10^{-4}$ as specified in Appendix A for non-pixel tasks.
4. **Evaluation (Energy MSE Metric)**: To compute the energy MSE metric reported in Table 2, integrate the learned model's dynamics starting from random test points using the fourth-order Runge-Kutta integrator (`scipy.integrate.solve_ivp`) with an error tolerance of $10^{-9}$. Measure the mean squared error between the true total energies and the predicted total energies along the integrated trajectories. Multiply the resulting MSE by $10^2$ as specified in Table 2.

## Build order
1. Implement the three-body problem data generation and simulation setup to create training and test trajectories using fourth-order Runge-Kutta integration.
2. Implement the 3-layer, 200 hidden unit fully-connected neural network with `tanh` activations representing $H_\theta(q, p)$.
3. Implement automatic differentiation to compute the in-graph gradients $\frac{\partial H_\theta}{\partial q}$ and $\frac{\partial H_\theta}{\partial p}$.
4. Implement the HNN loss function ($\mathcal{L}_{HNN}$) combining coordinate derivative targets with gradient terms.
5. Implement the training loop using the Adam optimizer (learning rate $10^{-3}$, batch size equal to dataset size, 2000 gradient steps, weight decay $10^{-4}$). Verify that loss computation and backpropagation run successfully.
6. Implement evaluation integration using `scipy.integrate.solve_ivp` with Runge-Kutta 4th order (`RK45` or equivalent RK4 implementation) and tolerance $10^{-9}$, computing trajectories from test initial conditions.
7. Compute the mean squared error between predicted total energies and true total energies over the rollout trajectories, scale the final MSE value by multiplying by $10^2$, and assign this scalar to `candidate_result`.

## Assumptions
- It is assumed that the three-body dataset generation follows standard gravitational n-body physics with unit masses and gravitational constant as implied by the paper's mention of running the same set of experiments on the three-body problem as the two-body problem (with masses $m_1=m_2=m_3=1$, $g=1$), and that trajectories consist of multiple time observations split into train/test sets similarly to Task 4.