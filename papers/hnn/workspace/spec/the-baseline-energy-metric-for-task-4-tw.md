## Equations / algorithm

1. **System & Hamiltonian (Task 4: Two-body problem):**
   The Hamiltonian for the two-body problem is given by:
   $$\mathcal{H} = \frac{|\mathbf{p}_{CM}|^2}{m_1 + m_2} + \frac{|\mathbf{p}_1|^2 + |\mathbf{p}_2|^2}{2\mu} + g \frac{m_1 m_2}{|q_1 - q_2|^2}$$
   where $\mu$ is the reduced mass, $\mathbf{p}_{CM}$ is the center of mass momentum, and parameters are set to $m_1 = m_2 = g = 1$. The system uses four pairs of $(\mathbf{p}, \mathbf{q})$ coordinates (8 degrees of freedom in total, restricted to zero center of mass momentum).

2. **Dataset Generation:**
   - Generate 1000 near-circular trajectories.
   - Initialize every trajectory with center of mass zero, total momentum zero, and radius $r = |\mathbf{q}_2 - \mathbf{q}_1|$ in the range $[0.5, 1.5]$.
   - Choose initial velocities that give perfectly circular orbits, then add Gaussian noise scaled by $\sigma^2 = 0.05$.
   - Use 4th-order Runge-Kutta integration to find 200 trajectories of 50 observations each. Perform an 80/20% train/test split over trajectories.

3. **Model Architecture:**
   - Two fully-connected neural networks: baseline model and Hamiltonian Neural Network (HNN).
   - Both models have 3 layers, 200 hidden units, and `tanh` activations.
   - Baseline model takes input vector $(\mathbf{q}, \mathbf{p})$ and directly outputs $(\partial \mathbf{q} / \partial t, \partial \mathbf{p} / \partial t)$.
   - HNN takes input coordinates $(\mathbf{q}, \mathbf{p})$, outputs a scalar energy-like value $\mathcal{H}_\theta$, and computes in-graph gradients to define dynamics via Equation 2:
     $$\frac{d\mathbf{q}}{dt} = \frac{\partial \mathcal{H}_\theta}{\partial \mathbf{p}}, \quad \frac{d\mathbf{p}}{dt} = -\frac{\partial \mathcal{H}_\theta}{\partial \q}$$

4. **Training Procedure:**
   - Optimizer: Adam with learning rate $10^{-3}$.
   - Batch size: 200 (total number of examples in the batch).
   - Epochs / iterations: trained for 10,000 gradient steps.
   - Weight decay: none used for Task 4 (or $10^{-4}$, noted as not changing results significantly).

5. **Evaluation & Energy Metric:**
   - To compute the energy metric (MSE between true and predicted total energies over integrated trajectories), integrate the models according to Equation 1 starting from a random test point using `scipy.integrate.solve_ivp` with a fourth-order Runge-Kutta method (`RK45` or equivalent RK4) and error tolerance set to $10^{-9}$.

## Build order

1. Implement the two-body Hamiltonian simulator using 4th-order Runge-Kutta integration, generating the 1000-trajectory dataset (200 trajectories of 50 observations each) with the specified initial conditions, radius range $[0.5, 1.5]$, and noise scale $\sigma^2 = 0.05$.
2. Implement the 80/20% train/test split over trajectories, yielding the training and test sets.
3. Build the 3-layer fully-connected neural network with 200 hidden units and `tanh` activations for the baseline model, taking vector input $(\mathbf{q}, \mathbf{p})$ and outputting time derivatives.
4. Build the HNN architecture taking $(\mathbf{q}, \mathbf{p})$, computing the scalar forward pass, and taking in-graph gradients with respect to inputs to form the Hamiltonian vector field.
5. Train the baseline model using the Adam optimizer at learning rate $10^{-3}$, batch size 200, for 10,000 gradient steps.
6. Compute the baseline energy metric by integrating the trained baseline model from a random test point using `scipy.integrate.solve_ivp` (RK4) with error tolerance $10^{-9}$, computing the Mean Squared Error against true total energy, and multiplying the result by $10^3$.
7. Write out as `candidate_result` the baseline model's energy metric multiplied by $10^3$.

## Assumptions

- Random seed for dataset generation, network weight initialization, and selection of the random test point for integration is fixed or averaged over standard default initializations (e.g., seed 0) since the paper does not specify a global RNG seed.