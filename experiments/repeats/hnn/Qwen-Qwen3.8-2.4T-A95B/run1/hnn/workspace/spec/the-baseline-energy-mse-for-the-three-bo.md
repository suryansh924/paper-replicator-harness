## Equations / algorithm

### Three-body problem setup

Three point masses with $m_1 = m_2 = m_3 = 1$ and gravitational constant $g = 1$ interact via Newtonian gravity. The state vector has 12 components: $(q_{1x}, q_{1y}, q_{2x}, q_{2y}, q_{3x}, q_{3y}, p_{1x}, p_{1y}, p_{2x}, p_{2y}, p_{3x}, p_{3y})$. The Hamiltonian is:

$$H = \sum_{i=1}^{3} \frac{|\mathbf{p}_i|^2}{2m_i} - \sum_{i<j} \frac{g\, m_i m_j}{|\mathbf{q}_i - \mathbf{q}_j|}$$

Hamilton's equations give the dynamics:
$$\frac{d\mathbf{q}_i}{dt} = \frac{\partial H}{\partial \mathbf{p}_i}, \quad \frac{d\mathbf{p}_i}{dt} = -\frac{\partial H}{\partial \mathbf{q}_i}$$

### Dataset generation

Generate 1000 three-body trajectories. Initialize each trajectory with center of mass at the origin and total momentum zero. Choose initial positions and velocities analogous to the two-body procedure (Section 4.1): start from a configuration that would give stable/circular-like orbits, then add Gaussian noise scaled by $\sigma^2 = 0.05$ to the velocities to introduce diversity. Integrate each trajectory using 4th-order Runge-Kutta to obtain 50 observations per trajectory. Perform an 80/20% train/test split over trajectories (800 train, 200 test).

### Baseline neural network

A fully-connected network that takes the 12-dimensional state vector $(\mathbf{q}, \mathbf{p})$ as input and directly outputs the 12-dimensional time-derivative vector $(\partial\mathbf{q}/\partial t,\, \partial\mathbf{p}/\partial t)$.

- Architecture: 3 layers (input → hidden → hidden → output), 200 hidden units per layer, tanh activations.
- Loss: L2 (MSE) between predicted and true time derivatives. Use analytic derivatives computed from Hamilton's equations as targets.
- Optimizer: Adam with learning rate $10^{-3}$.
- Batch size: 200.
- Training duration: 10,000 gradient steps.
- No weight decay (per Appendix B for the two-body task; assumed same here).

### Energy MSE evaluation metric

After training, evaluate the energy MSE:
1. Select a random test-set initial condition $(\mathbf{q}_0, \mathbf{p}_0)$.
2. Integrate the trained baseline model's predicted dynamics forward in time using `scipy.integrate.solve_ivp` with method `'RK45'` (4th-order Runge-Kutta) and error tolerance `rtol=1e-9, atol=1e-9`. Integrate over a time span comparable to the training trajectories (50 time units, 50 observations).
3. At each integration time step, compute the true total energy $H_{\text{true}}(\mathbf{q}(t), \mathbf{p}(t))$ using the analytic Hamiltonian formula above.
4. Compute $\text{Energy MSE} = \frac{1}{T}\sum_{t} \left(H_{\text{predicted}}(t) - H_{\text{true}}(t)\right)^2$ where $H_{\text{predicted}}(t)$ is the total energy computed along the model-predicted trajectory and $H_{\text{true}}(t)$ is the energy of the ground-truth trajectory at the same time. (Since the baseline does not conserve energy, its predicted trajectory diverges, causing energy to drift.)
5. Average this MSE over all test trajectories.

### Training schedule (operational)

Since the paper uses Adam (a first-order optimizer) for 10,000 steps, no L-BFGS warm-start is needed. The training procedure is:
- Initialize network weights (standard Xavier/Glorot initialization for tanh networks).
- Run Adam optimizer for exactly 10,000 gradient steps with learning rate $10^{-3}$, batch size 200, full training set of 800 trajectories × 50 observations = 40,000 data points.
- No learning rate schedule is mentioned; use constant lr = $10^{-3}$.

### Reporting

The paper reports all values in Table 2 multiplied by $10^2$. The baseline energy MSE entry is reported as `1.1e4` (in units of $\times 10^2$). The raw energy MSE is therefore $1.1\times 10^4 \times 10^{-2} = 110$ in natural units. However, the target quantity is the **reported table value**: the raw energy MSE multiplied by $10^2$, which equals the number appearing in the table.

## Build order

1. **Implement the three-body Hamiltonian and its analytic derivatives.** Write functions to compute $H(\mathbf{q}, \mathbf{p})$ and the symplectic gradient $(\partial H/\partial \mathbf{p},\, -\partial H/\partial \mathbf{q})$ for three bodies with $m_i = 1$, $g = 1$. This is the foundation; without correct derivatives, neither data generation nor training targets will be valid.

2. **Generate the three-body dataset.** Using the Hamiltonian from step 1, create 1000 trajectories of 50 observations each via RK4 integration. Initialize with zero center-of-mass, zero total momentum, and add Gaussian noise ($\sigma^2 = 0.05$) to velocities. Split 80/20 over trajectories. Depends on step 1 for the integrator's right-hand side.

3. **Build the baseline neural network model.** Construct a fully-connected network: input dim 12 → 200 (tanh) → 200 (tanh) → output dim 12. This network directly predicts $(\dot{\mathbf{q}}, \dot{\mathbf{p}})$. Depends on knowing the state dimensionality from step 1.

4. **Train the baseline model.** Use Adam optimizer, lr = $10^{-3}$, batch size 200, for 10,000 gradient steps. Loss is MSE between network output and analytic time derivatives from step 1. Training data from step 2. Skipping step 2 means no training data; skipping step 1 means no targets.

5. **Evaluate energy MSE on the test set.** For each test trajectory, integrate the trained baseline model forward using `scipy.integrate.solve_ivp` (RK45, tolerance $10^{-9}$) from the test initial condition over the same time span as the data. At each time point, compute the true Hamiltonian energy of the model-predicted state and compare to the ground-truth energy at that time. Compute MSE over time steps, then average over all test trajectories. Depends on steps 1 (energy formula), 2 (test set), and 4 (trained model).

6. **Compute and write out `candidate_result`.** Multiply the raw average energy MSE (from step 5) by $10^2$. Write out this single scalar as `candidate_result`. This is the baseline energy MSE for the three-body problem as it appears in Table 2 of the paper (i.e., the mean squared error between the true total energy and the energy along the baseline-model-predicted trajectory, averaged over test trajectories, scaled by a factor of 100).

## Assumptions

- **Three-body initialization details are not specified.** The paper describes the two-body initialization (near-circular orbits, radius in [0.5, 1.5], noise $\sigma^2 = 0.05$) but only says "we ran the same set of experiments" for the three-body problem. We assume analogous initialization: three bodies arranged in a roughly equilateral/circular configuration with appropriate velocities for quasi-stable orbits, plus Gaussian noise with $\sigma^2 = 0.05$ on velocities.

- **Integration time span for energy evaluation.** The paper does not explicitly state the integration duration for the energy MSE metric on the three-body problem. We assume it matches the trajectory length used for data generation (50 time units, 50 observations), consistent with the two-body evaluation.

- **No weight decay for the three-body task.** Appendix B states no weight decay was used for the two-body task. We assume the same for three-body.

- **Number of test trajectories for energy MSE averaging.** With 200 test trajectories (20% of 1000), we average the energy MSE over all 200. The paper reports confidence intervals suggesting multiple seeds/runs.

- **The energy MSE is computed as the MSE between the true energy at ground-truth states and the true energy evaluated at model-predicted states.** The paper says "we integrated our models according to Equation 1 starting from a random test point. Then we used MSE to measure how much a given model's dynamics diverged from the ground truth." We interpret this as: integrate the model, compute $H$ at each predicted state, compare to $H$ at the corresponding ground-truth state, and take MSE over time.

- **Random seed and number of training runs.** The paper reports mean ± confidence interval, implying multiple runs. For a single reproduction, we use one run with a fixed random seed. The reported value is the mean across seeds.

- **The ×10² scaling.** Table 2 states "All values are multiplied by 10²." The baseline energy MSE entry is 1.1e4 in these scaled units. The `candidate_result` is this scaled value (raw MSE × 100).