## Equations / algorithm

Task 4: Two-body problem. The system involves two point particles interacting via an attractive force (gravity). The Hamiltonian is given by:
$$\mathcal{H} = \frac{|\mathbf{p}_{CM}|^2}{m_1 + m_2} + \frac{|\mathbf{p}_1|^2 + |\mathbf{p}_2|^2}{2\mu} + g \frac{m_1 m_2}{|\mathbf{q}_1 - \mathbf{q}_2|^2}$$
where $\mu$ is the reduced mass, $\mathbf{p}_{CM}$ is the momentum of the center of mass, $m_1 = m_2 = g = 1$, and $r = |\mathbf{q}_2 - \mathbf{q}_1|$ ranges in $[0.5, 1.5]$.

Data generation:
- Generate 1000 near-circular, two-body trajectories with center of mass zero and total momentum zero.
- Initialize with radius $r \in [0.5, 1.5]$, choose initial velocities that give perfectly circular orbits, and add Gaussian noise scaled by $\sigma^2 = 0.05$.
- Use fourth-order Runge-Kutta integration to find 200 trajectories of 50 observations each. Perform an 80/20% train/test set split over trajectories (160 train trajectories, 40 test trajectories).

Model architecture & Training:
- Fully-connected neural network with 3 layers, 200 hidden units, and $\text{tanh}$ activations.
- Loss function for HNN:
$$\mathcal{L}_{HNN} = \left\| \frac{\partial \mathcal{H}_\theta}{\partial \mathbf{p}} - \frac{\partial \mathbf{q}}{\partial t} \right\|_2^2 + \left\| \frac{\partial \mathcal{H}_\theta}{\partial \mathbf{q}} + \frac{\partial \mathbf{p}}{\partial t} \right\|_2^2$$
- Optimizer: Adam with learning rate $10^{-3}$.
- Batch size: 200.
- Training duration: 10,000 gradient steps.
- Baseline model: Directly outputs $(\partial \mathbf{q}/\partial t, \partial \mathbf{p}/\partial t)$.
- Evaluation metric: $L_2$ test loss (multiplied by $10^9$ for Task 4 baseline test loss presentation in Table 1).

## Build order

1. **Data Generation Pipeline**: Implement the two-body simulation using fourth-order Runge-Kutta integration with initial conditions for circular orbits, center of mass zero, total momentum zero, radius $r \in [0.5, 1.5]$, and Gaussian noise $\sigma^2 = 0.05$ to produce 200 trajectories of 50 observations each. Split into 80% train and 20% test sets.
2. **Baseline Neural Network**: Implement a 3-layer fully-connected network with 200 hidden units and $\text{tanh}$ activations taking state coordinates $(\mathbf{q}, \mathbf{p})$ and predicting time derivatives directly.
3. **Baseline Training**: Train the baseline model using the Adam optimizer (learning rate $10^{-3}$, batch size 200) for 10,000 gradient steps on the training set.
4. **Baseline Evaluation**: Compute the $L_2$ test loss over the test set trajectories for the baseline model, multiply by $10^9$, and write out this scalar value as `candidate_result`.

## Assumptions

- The test loss reported in Table 1 for Task 4 Baseline is computed as the mean squared error ($L_2$ loss) between predicted and true derivatives evaluated across all samples in the test dataset.