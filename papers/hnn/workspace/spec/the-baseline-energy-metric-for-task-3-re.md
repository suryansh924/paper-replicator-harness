## Equations / algorithm

1. **System & Data (Task 3: Real Pendulum)**:
   - Dataset from Schmidt \& Lipson (Science 2009) containing position and momentum coordinates $(q, p)$ from a real pendulum with friction.
   - Training/test split: The first $4/5$ of the single trajectory is used for training, and the last $1/5$ is used for evaluation/testing.
   - Model architecture: Fully-connected neural network with 3 layers, 200 hidden units, and $\tanh$ activations, mapping vector input $(q, p)$ to a scalar Hamiltonian $H_\theta(q, p)$.

2. **HNN Training Objective**:
   - Loss function (Equation 3 in paper):
     $$\mathcal{L}_{HNN} = \left\| \frac{\partial H_\theta}{\partial p} - \frac{\partial q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_\theta}{\partial q} + \frac{\partial p}{\partial t} \right\|_2^2$$
   - Optimizer: Adam optimizer with learning rate $10^{-3}$, weight decay $10^{-4}$, batch size equal to the total number of training examples, trained for 2000 gradient steps.

3. **Energy Metric Evaluation**:
   - To determine the energy metric (mean squared error between true and predicted dynamics over integrated trajectories):
     - Integrate the baseline model or HNN according to Equation 1 starting from a random test point:
       $$(q_1, p_1) = (q_0, p_0) + \int_{t_0}^{t_1} S(q, p) dt$$
     - Integration performed using the fourth-order Runge-Kutta integrator (`scipy.integrate.solve_ivp`) with error tolerance set to $10^{-9}$.
     - Compute the Mean Squared Error (MSE) between the integrated predicted trajectory coordinates and the true test trajectory coordinates over the evaluation span.
     - Multiply the resulting MSE by $10^3$ as specified by Table 1 convention.

## Build order

1. **Data Ingestion and Preprocessing**: Load the real pendulum trajectory data from Schmidt \& Lipson (2009), construct the $4/5$ train and $1/5$ test partition as detailed in Appendix A.
2. **Baseline / HNN Model Construction**: Implement the 3-layer, 200 hidden unit, $\tanh$ activation fully-connected neural network to parameterize $H_\theta(q, p)$, and construct the automatic differentiation graph to compute gradients $\frac{\partial H_\theta}{\partial q}$ and $\frac{\partial H_\theta}{\partial p}$.
3. **Model Training**: Train the baseline model (directly predicting time derivatives) and the HNN model (optimizing Equation 3 via Adam with lr=$10^{-3}$, weight decay=$10^{-4}$, batch size = full train set, 2000 steps).
4. **Trajectory Integration**: Implement the ODE integration loop using `scipy.integrate.solve_ivp` (RK4, tolerance $10^{-9}$) starting from random test points to generate predicted time-series trajectories for $(q, p)$.
5. **Metric Computation**: Compute the Mean Squared Error (MSE) between the predicted integrated trajectory and the ground truth test trajectory, then multiply by $10^3$ to produce the final scalar value `candidate_result` representing the baseline energy metric for Task 3.

## Assumptions

- The evaluation random test points and exact time span for integration follow the last $1/5$ test split of the Schmidt \& Lipson dataset as described in Appendix A.