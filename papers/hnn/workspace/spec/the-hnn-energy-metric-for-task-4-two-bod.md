## Equations / algorithm

1. **System Hamiltonian (Task 4: Two-body problem)**:
   $$\mathcal{H} = \frac{|\mathbf{p}_{CM}|^2}{m_1 + m_2} + \frac{|\mathbf{p}_1|^2 + |\mathbf{p}_2|^2}{2\mu} + g \frac{m_1 m_2}{|\mathbf{q}_1 - \mathbf{q}_2|}$$ 
   where $\mu = \frac{m_1 m_2}{m_1 + m_2}$ is the reduced mass, $m_1 = m_2 = g = 1$, and total momentum of the center of mass $\mathbf{p}_{CM} = \mathbf{p}_1 + \mathbf{p}_2 = 0$.

2. **Dataset Generation**:
   - Generate 1000 near-circular two-body trajectories.
   - Initialize with center of mass zero, total momentum zero, and radius $r = |\mathbf{q}_2 - \mathbf{q}_1| \in [0.5, 1.5]$.
   - Initial velocities set to give perfectly circular orbits, scaled with Gaussian noise ($\sigma^2 = 0.05$).
   - Use 4th-order Runge-Kutta integration (`scipy.integrate.solve_ivp` with tolerance $10^{-9}$ or equivalent RK4) to find 200 trajectories of 50 observations each. Perform an 80/20% train/test split over trajectories.

3. **HNN Architecture and Training**:
   - Architecture: 3 layers, 200 hidden units, `tanh` activations.
   - Optimizer: Adam with learning rate $10^{-3}$.
   - Batch size: 200 (total number of training examples).
   - Training duration: 10,000 gradient steps.
   - Loss Function (Equation 3):
     $$\mathcal{L}_{HNN} = \left\| \frac{\partial \mathcal{H}_\theta}{\partial \mathbf{p}} - \frac{\partial \mathbf{q}}{\partial t} \right\|_2^2 + \left\| \frac{\partial \mathcal{H}_\theta}{\partial \mathbf{q}} + \frac{\partial \mathbf{p}}{\partial t} \right\|_2^2$$

4. **Energy Metric Evaluation**:
   - To determine the energy metric (MSE between true and predicted total energies over integrated trajectories), integrate models according to Equation 1 starting from a random test point using scipy's 4th-order Runge-Kutta integrator (`scipy.integrate.solve_ivp`) with error tolerance $10^{-9}$.
   - Multiply the resulting energy MSE by $10^3$ as specified in Table 1.

## Build order

1. Implement the two-body physics simulator using 4th-order Runge-Kutta integration (`scipy.integrate.solve_ivp`, tolerance $10^{-9}$) to generate the 200 trajectories of 50 observations each, applying the 80/20% train/test split over trajectories (depends on exact initial coordinate sampling rules for near-circular orbits with $\sigma^2 = 0.05$ noise).
2. Construct the Hamiltonian Neural Network (HNN) architecture: 3 fully-connected layers with 200 hidden units and `tanh` activations taking concatenated $(\mathbf{q}, \mathbf{p})$ input and outputting a scalar energy-like value $\mathcal{H}_\theta$.
3. Implement the HNN training loop: compute in-graph gradients of $\mathcal{H}_\theta$ w.r.t inputs to obtain predicted time derivatives via Hamilton's equations, and optimize using the Adam optimizer (learning rate $10^{-3}$, batch size 200, 10,000 gradient steps).
4. Implement the evaluation pipeline: integrate trained model dynamics from random test points using `scipy.integrate.solve_ivp` (tolerance $10^{-9}$), compute the mean squared error (MSE) between the predicted total energy and the ground truth total energy across the integration trajectory, and multiply by $10^3$ to produce `candidate_result`.

## Assumptions

- The random number generator seed used for initializing trajectory coordinates, noise generation, and network weight initialization is set to a default (e.g., seed 0) since the paper does not specify a global random seed.