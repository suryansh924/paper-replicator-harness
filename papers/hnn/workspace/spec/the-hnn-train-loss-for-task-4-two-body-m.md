## Equations / algorithm

For Task 4 (Two-body problem), the Hamiltonian is given by Equation 6:
$$\mathcal{H} = \frac{|\mathbf{p}_{CM}|^2}{m_1 + m_2} + \frac{|\mathbf{p}_1|^2 + |\mathbf{p}_2|^2}{2\mu} + g \frac{m_1 m_2}{|q_1 - q_2|}$$
where $\mu$ is the reduced mass, $m_1 = m_2 = g = 1$, and center of mass momentum $\mathbf{p}_{CM} = 0$. The system state consists of four $(p, q)$ coordinate pairs (eight degrees of freedom representing $x$ and $y$ position and momentum coordinates of the two bodies).

The Hamiltonian Neural Network (HNN) parameterizes $\mathcal{H}_\theta$ using a fully-connected neural network with 3 hidden layers, 200 hidden units per layer, and `tanh` activations. The model consumes coordinates and outputs a scalar energy-like value. Before computing the loss, the in-graph gradient of the output with respect to the input coordinates is computed to obtain time derivatives via Hamilton's equations:
$$\frac{dq}{dt} = \frac{\partial \mathcal{H}_\theta}{\partial p}, \quad \frac{dp}{dt} = -\$\frac{\partial \mathcal{H}_\theta}{\partial q}$$

The loss function for training the HNN is the $L_2$ loss on these time derivatives (Equation 3):
$$\mathcal{L}_{HNN} = \left\| \frac{\partial \mathcal{H}_\theta}{\partial p} - \frac{\partial q}{\partial t} \right\|_2^2 + \left\| \frac{\partial \mathcal{H}_\theta}{\partial q} + \frac{\partial p}{\partial t} \right\|_2^2$$

Training parameters for Task 4:
- Optimizer: Adam
- Learning rate: $10^{-3}$
- Batch size: 200 (equal to the total number of examples in the batch setup described in Section 4.1)
- Total gradient steps: 10,000
- Weight decay: none (or $10^{-4}$, noted as having no significant impact in Appendix B)
- Dataset generation: 1000 near-circular trajectories generated using 4th-order Runge-Kutta integration, initialized with center of mass zero, total momentum zero, radius $r = \|q_2 - q_1\|$ in $[0.5, 1.5]$, circular velocities perturbed with Gaussian noise scaled by $\sigma^2 = 0.05$. Each trajectory contains 50 observations. 80/20 train/test split over trajectories (yielding 800 train trajectories, i.e., 800 examples when batch size equals dataset size or structured via batching).

## Build order

1. **Data Generation Module**: Implement the two-body simulation using 4th-order Runge-Kutta (`scipy.integrate.solve_ivp`) with the analytical Hamiltonian (Eq. 6) to generate 1000 trajectories of 50 observations each, using the specified initial conditions, radius range, and noise scaling ($\sigma^2 = 0.05$). Perform an 80/20 train/test split over trajectories.
2. **HNN Architecture Module**: Build a fully-connected neural network with 3 layers, 200 hidden units, and `tanh` activations that takes state vector inputs and outputs a scalar $\mathcal{H}_\theta$.
3. **Gradient Loss Module**: Implement automatic differentiation to compute the gradients $\frac{\partial \mathcal{H}_\theta}{\partial p}$ and $\frac{\partial \mathcal{H}_\theta}{\partial q}$, and construct the $L_2$ training loss function ($\mathcal{L}_{HNN}$) matching Equation 3.
4. **Training Loop**: Initialize the Adam optimizer with learning rate $10^{-3}$, batch size 200, and train the model for 10,000 gradient steps on the training set.
5. **Evaluation & Metric Extraction**: Compute the final train loss by evaluating $\mathcal{L}_{HNN}$ over the training dataset, multiply the resulting scalar loss value by $10^9$, and write out this exact scalar as `candidate_result`.

## Assumptions

- Dataset size interpretation: Section 4.1 states "1000 near-circular, two-body trajectories... 200 trajectories of 50 observations each" (there is a minor text discrepancy between 1000 generated vs 200 integrated/used; we assume 1000 trajectories are generated and split 80/20, or batch size 200 matches the generated/split set size per batch iteration).
- Weight decay: Section 4.1 / Appendix B notes no weight decay was used for Task 4 (or $10^{-4}$ with no significant difference); we assume zero weight decay.