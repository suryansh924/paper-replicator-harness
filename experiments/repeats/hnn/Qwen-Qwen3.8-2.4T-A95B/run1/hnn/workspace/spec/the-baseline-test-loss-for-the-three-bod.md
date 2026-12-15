## Equations / algorithm

### Three-body problem setup

Simulate the gravitational three-body problem with three point masses $m_1 = m_2 = m_3 = 1$ and gravitational constant $g = 1$. The state of the system is described by 12 coordinates: $(q_1, p_1, q_2, p_2, q_3, p_3)$ where each $q_i, p_i \in \mathbb{R}^2$ (x and y components). The Hamiltonian is:

$$H = \sum_{i=1}^{3} \frac{|p_i|^2}{2m_i} - g\sum_{i<j} \frac{m_i m_j}{|q_i - q_j|}$$

The equations of motion follow from Hamilton's equations (Eq. 2 in the paper):
$$\frac{dq_i}{dt} = \frac{\partial H}{\partial p_i}, \quad \frac{dp_i}{dt} = -\frac{\partial H}{\partial q_i}$$

### Dataset generation

1. Initialize trajectories with center of mass at the origin and total momentum zero.
2. Choose initial positions and velocities to produce near-circular or bounded orbits. Add Gaussian noise to initial velocities scaled by a factor of $\sigma^2 = 0.05$ (following the two-body procedure in Section 4.1).
3. Integrate each trajectory using fourth-order Runge-Kutta (`scipy.integrate.solve_ivp` with `method='RK45'` or explicit RK4, error tolerance $10^{-9}$) to obtain 50 observations per trajectory.
4. Generate 1000 trajectories total.
5. Perform an 80/20% train/test split over trajectories (800 train, 200 test).
6. Compute analytic time derivatives $\partial q_i/\partial t$ and $\partial p_i/\partial t$ from the Hamiltonian equations of motion as targets.

### Baseline neural network model

The baseline is a fully-connected neural network that takes the 12-dimensional state vector $(q_1, p_1, q_2, p_2, q_3, p_3)$ as input and directly outputs the 12-dimensional time-derivative vector $(\partial q_1/\partial t, \partial p_1/\partial t, \ldots)$.

- Architecture: 3 layers (1 input layer, 2 hidden layers, 1 output layer), 200 hidden units per hidden layer, `tanh` activations on hidden layers, linear output.
- Loss: L2 (mean squared error) between predicted and true time derivatives.

### Training procedure

- Optimizer: Adam with learning rate $10^{-3}$.
- Batch size: 200.
- Number of gradient steps: 10,000.
- No weight decay (following Appendix B: "We did not use weight decay on this task").
- Full training on CPU.

Because the paper specifies Adam as the optimizer with 10,000 gradient steps and does not mention L-BFGS or any second-order method for this task, no warm-start schedule is needed. Train with Adam for exactly 10,000 steps.

### Evaluation: Test loss

After training, compute the L2 test loss on the held-out 20% of trajectories:

$$\mathcal{L}_{\text{test}} = \frac{1}{N_{\text{test}}} \sum_{j=1}^{N_{\text{test}}} \left\| \hat{S}(q_j, p_j) - S_{\text{true}}(q_j, p_j) \right\|^2$$

where $\hat{S}$ is the baseline network's predicted time-derivative vector, $S_{\text{true}}$ is the analytic derivative, and $N_{\text{test}}$ is the total number of test observations (200 trajectories × 50 observations = 10,000 data points). The norm is over the 12-dimensional derivative vector. This is a mean over all test data points.

The reported value in Table 2 is this test loss multiplied by $10^2$.

### Reporting

The paper reports mean ± confidence interval over multiple random seeds. The target value corresponds to the mean baseline test loss × $10^2$. To reproduce, run the experiment over multiple random seeds (the paper appears to use ~10+ seeds based on the two-body supplementary figures) and report the mean.

## Build order

1. **Implement the three-body Hamiltonian and equations of motion.** Write functions to compute $H(q,p)$ and the symplectic gradient $S_H = (\partial H/\partial p, -\partial H/\partial q)$ for three bodies with $m_i=1$, $g=1$. This is the foundation; without correct derivatives, no data can be generated.

2. **Implement the trajectory integrator.** Use `scipy.integrate.solve_ivp` with RK45 (or explicit RK4) and tolerance $10^{-9}$ to integrate the equations of motion from initial conditions. Each trajectory produces 50 evenly-spaced observations of the 12-dimensional state. Depends on step 1 for the RHS of the ODE.

3. **Implement dataset generation.** Sample 1000 initial conditions: center of mass at origin, total momentum zero, near-circular configurations with Gaussian velocity noise ($\sigma^2 = 0.05$). Integrate all trajectories. Compute analytic time derivatives at each observation point. Perform 80/20 train/test split over trajectories. Depends on steps 1–2.

4. **Implement the baseline neural network.** A fully-connected network: input dim 12 → 200 (tanh) → 200 (tanh) → output dim 12 (linear). Depends on nothing from previous steps architecturally, but will consume data from step 3.

5. **Implement the training loop.** Adam optimizer, lr = $10^{-3}$, batch size 200, 10,000 gradient steps, L2 loss between network output and analytic time derivatives. No weight decay. Depends on steps 3 and 4.

6. **Implement test loss evaluation.** After training completes, compute the mean L2 loss over all test-set observations (10,000 points). Multiply the result by $10^2$. Average over multiple random seeds (at least 10) to get the mean. Depends on step 5.

7. **Write out `candidate_result`.** The single scalar to report is: **the mean (over random seeds) of the baseline model's L2 test loss on the three-body problem, multiplied by $10^2$**. Specifically, this is $10^2 \times \frac{1}{N_{\text{test}}}\sum_j \|\hat{S}(x_j) - S_{\text{true}}(x_j)\|^2$ averaged over seeds, where the sum is over all test observations and the squared norm is over the 12-dimensional derivative vector. This is the value in the "Baseline / Test loss" column of Table 2.

## Assumptions

- **Initial condition sampling for three-body:** The paper does not explicitly describe how three-body initial conditions are sampled (unlike the two-body case which specifies radius range [0.5, 1.5]). We assume a similar procedure: near-circular/bounded configurations with Gaussian velocity noise scaled by $\sigma^2 = 0.05$, center of mass and total momentum set to zero. The specific geometry (e.g., equilateral triangle, collinear, or random bounded configurations) is assumed to follow a natural generalization of the two-body setup.

- **Number of trajectories and observations:** We assume 1000 trajectories of 50 observations each, matching the two-body problem setup, since the paper says "we ran the same set of experiments" for the three-body problem.

- **Number of random seeds for reporting:** The paper reports mean ± confidence interval but does not state the exact number of seeds. We assume at least 10 seeds based on the two-body supplementary figures (Figure B.2 shows 12 seeds).

- **Loss computation (mean vs. sum):** We assume the L2 test loss is computed as a mean over all test data points (standard practice), not a sum. The paper says "L2 test loss" without further specification.

- **No weight decay:** Appendix B states "We did not use weight decay on this task" for the two-body problem, and the three-body experiments follow the same setup.

- **Optimizer is Adam, not L-BFGS:** The paper explicitly states Adam optimizer with lr $10^{-3}$ for all tasks in Sections 3.1 and 4.1. No second-order optimizer is mentioned, so no warm-start schedule is needed.