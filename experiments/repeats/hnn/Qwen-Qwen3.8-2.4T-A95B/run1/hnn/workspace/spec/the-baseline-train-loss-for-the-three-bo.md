## Equations / algorithm

### Three-body problem setup

Simulate the gravitational three-body problem with three point masses $m_1 = m_2 = m_3 = 1$ and gravitational constant $g = 1$. The state is described by 12 canonical coordinates: $(q_1, q_2, q_3, p_1, p_2, p_3)$ where each $q_i, p_i \in \mathbb{R}^2$ (x and y components). The Hamiltonian is:

$$H = \sum_{i=1}^{3} \frac{|p_i|^2}{2m_i} - g \sum_{i<j} \frac{m_i m_j}{|q_i - q_j|}$$

Hamilton's equations give the dynamics:
$$\frac{dq_i}{dt} = \frac{\partial H}{\partial p_i} = \frac{p_i}{m_i}, \quad \frac{dp_i}{dt} = -\frac{\partial H}{\partial q_i}$$

### Dataset generation

1. Initialize trajectories with center of mass at the origin and total momentum zero.
2. Generate 1000 near-circular three-body trajectories. Initialize with configurations giving circular orbits, then add Gaussian noise scaled by $\sigma^2 = 0.05$ to the initial velocities.
3. Integrate using fourth-order Runge-Kutta (`scipy.integrate.solve_ivp`, method `'RK45'` or `'DOP853'` with `rtol=1e-9, atol=1e-9`) to produce 200 trajectories of 50 observations each.
4. Perform an 80/20% train/test split over trajectories (160 train, 40 test).
5. Each observation is a 12-dimensional vector: $(q_{1x}, q_{1y}, q_{2x}, q_{2y}, q_{3x}, q_{3y}, p_{1x}, p_{1y}, p_{2x}, p_{2y}, p_{3x}, p_{3y})$.
6. Compute analytic time derivatives $\dot{q}_i, \dot{p}_i$ as targets (from Hamilton's equations above).

### Baseline neural network architecture

- Input: 12-dimensional state vector $(q_1, q_2, q_3, p_1, p_2, p_3)$
- Output: 12-dimensional vector $(\dot{q}_1, \dot{q}_2, \dot{q}_3, \dot{p}_1, \dot{p}_2, \dot{p}_3)$ predicted directly
- Architecture: 3 fully-connected layers, 200 hidden units per layer, `tanh` activations
- No weight decay (Appendix B states weight decay was not used for the two-body task and results did not change significantly; assume same for three-body)

### Loss function (baseline)

$$L_{\text{baseline}} = \left\| \hat{S}(q,p) - S_{\text{true}}(q,p) \right\|^2$$

where $\hat{S}$ is the network output and $S_{\text{true}} = (\dot{q}_1, \dot{q}_2, \dot{q}_3, \dot{p}_1, \dot{p}_2, \dot{p}_3)$ are the analytic derivatives. This is the mean squared error over all 12 output dimensions, averaged over the batch.

### Training procedure

- Optimizer: Adam with learning rate $10^{-3}$
- Batch size: 200
- Number of gradient steps: 10,000
- Full training set size: 160 trajectories × 50 observations = 8000 samples
- Train on the full training set; report the L2 train loss at the end of training

### Metric computation

The **train loss** reported in Table 2 is the L2 loss (mean squared error between predicted and true time derivatives) computed over the entire training set after training completes. The value in the table is multiplied by $10^2$.

Specifically:
$$\text{Reported Train Loss} = \frac{1}{N_{\text{train}}} \sum_{i=1}^{N_{\text{train}}} \| \hat{S}_i - S_i \|^2 \times 10^2$$

where $N_{\text{train}} = 8000$ and $\|\cdot\|^2$ is the squared L2 norm over the 12-dimensional output.

## Build order

1. **Implement the three-body Hamiltonian and its equations of motion.** Write a function that, given the 12-dimensional state $(q_1, q_2, q_3, p_1, p_2, p_3)$, returns the 12-dimensional time derivative $(\dot{q}_1, \dot{q}_2, \dot{q}_3, \dot{p}_1, \dot{p}_2, \dot{p}_3)$ using $m_i = 1$, $g = 1$. This is needed by both the data generator and the target computation.

2. **Generate the dataset.** Using the dynamics from step 1, initialize 1000 near-circular three-body configurations (center of mass zero, total momentum zero), add Gaussian noise with $\sigma^2 = 0.05$ to initial velocities, integrate with RK4 via `scipy.integrate.solve_ivp` (tolerance $10^{-9}$) to get 200 trajectories of 50 time steps each. Store both states and their analytic time derivatives. Perform 80/20 train/test split over trajectories. Depends on step 1 for the ODE right-hand side.

3. **Build the baseline neural network.** Construct a fully-connected network: input dim 12 → hidden 200 (tanh) → hidden 200 (tanh) → hidden 200 (tanh) → output dim 12. No weight decay. Depends on step 2 for knowing input/output dimensions.

4. **Train the baseline network.** Use Adam optimizer with learning rate $10^{-3}$, batch size 200, for 10,000 gradient steps. The loss is MSE between the network's 12-dim output and the analytic 12-dim time derivatives, averaged over the batch. Train on the 8000 training samples from step 2. Depends on steps 2 and 3.

5. **Compute and report the final train loss.** After training completes (10,000 steps), evaluate the L2 loss (MSE over all 12 output dimensions, averaged over all 8000 training samples) on the full training set. Multiply this scalar by $10^2$. Write out this single scalar as `candidate_result`. This is the mean squared error between the baseline network's predicted time derivatives and the true analytic time derivatives, averaged over all training samples, multiplied by 100. Depends on steps 2 and 4.

## Assumptions

- **Three-body initialization geometry:** The paper does not specify the exact initial configuration for three-body trajectories (e.g., equilateral triangle, figure-eight, hierarchical). We assume a symmetric configuration (e.g., equilateral triangle with equal masses) perturbed by the stated noise, analogous to the near-circular two-body setup.
- **Number of trajectories and observations:** The paper states "1000 near-circular, two-body trajectories" and "200 trajectories of 50 observations each" for the two-body problem. We assume the same data generation protocol (200 trajectories, 50 observations, 80/20 split) applies to the three-body problem since the paper says "we ran the same set of experiments."
- **No weight decay:** Appendix B states weight decay was not used for the two-body task. We assume the same for the three-body task.
- **Training steps and batch size:** The paper states 10,000 gradient steps and batch size 200 for the two-body problem. We assume identical hyperparameters for the three-body problem.
- **Loss definition:** The L2 train loss is interpreted as mean squared error (averaged over samples and output dimensions) between predicted and true time derivatives. The paper uses "L2 loss" terminology.
- **Noise on data:** The paper does not explicitly state whether observation noise is added to the three-body dataset. For the two-body problem, no observation noise is mentioned (only velocity perturbation noise). We assume no additional observation noise for the three-body problem.
- **Optimizer:** Adam with lr=1e-3 is used (not L-BFGS), as stated in Section 3.1 and applied to all tasks. No warm-start with a second-order optimizer is needed since Adam is the sole optimizer here.