## Equations / algorithm

### Task 4: Two-Body Problem — Baseline Neural Network Test Loss

**System Hamiltonian (for data generation only):**

$$H = \frac{|\mathbf{p}_{CM}|^2}{m_1+m_2} + \frac{|\mathbf{p}_1|^2 + |\mathbf{p}_2|^2}{2\mu} + \frac{g\,m_1 m_2}{|\mathbf{q}_1 - \mathbf{q}_2|}$$

with $m_1 = m_2 = g = 1$, $\mathbf{p}_{CM} = \mathbf{0}$, and reduced mass $\mu = m_1 m_2/(m_1+m_2) = 0.5$.

**State vector:** 8-dimensional: $(x_1, y_1, x_2, y_2, p_{x_1}, p_{y_1}, p_{x_2}, p_{y_2})$.

**Data generation:**
1. Sample 1000 initial conditions with center of mass at origin, total momentum zero, and inter-body radius $r = \|\mathbf{q}_2 - \mathbf{q}_1\|$ drawn uniformly from $[0.5, 1.5]$.
2. Compute the velocity for a perfectly circular orbit at radius $r$: each body moves tangentially with speed $v = \sqrt{g/(2r)}$ (since $m_1=m_2=1$, each body orbits the COM at distance $r/2$ with $v = \sqrt{g m / (2r)}$ where the other mass provides the gravitational pull; equivalently $v = \sqrt{g/(2r)}$ per body).
3. Add Gaussian noise with standard deviation $\sigma = 0.05$ to the initial velocities.
4. Integrate each trajectory using 4th-order Runge-Kutta (`scipy.integrate.solve_ivp`, method `'RK45'` or `'DOP853'` with `rtol=1e-9`, `atol=1e-9`) to produce 50 observations per trajectory.
5. Select 200 trajectories from the 1000 generated.
6. Perform an 80/20% train/test split over trajectories: 160 training trajectories, 40 test trajectories.
7. Compute analytic time derivatives $\dot{\mathbf{q}}, \dot{\mathbf{p}}$ from the Hamiltonian equations of motion as targets.

**Baseline model architecture:**
- Input: 8-dimensional state vector $(q, p)$.
- Output: 8-dimensional vector $(\partial q/\partial t, \partial p/\partial t)$ predicted directly.
- 3 fully-connected layers, 200 hidden units per layer, `tanh` activations.
- No weight decay.

**Training:**
- Optimizer: Adam with learning rate $10^{-3}$.
- Batch size: 200.
- Number of gradient steps: 10,000.
- Loss: L2 (mean squared error) between predicted and true time derivatives:
$$L_{\text{baseline}} = \left\| \hat{\dot{\mathbf{s}}} - \dot{\mathbf{s}} \right\|^2$$
where $\mathbf{s} = (q, p)$ and the norm is the mean squared error over all components and all samples in the batch.

**Evaluation:**
- After training, compute the L2 loss (MSE between predicted and true derivatives) on the held-out test set (40 trajectories × 50 observations = 2000 test points).
- The reported value in Table 1 is this test loss multiplied by $10^9$ (the table header says ×10³, but the row annotation says ×10⁶, giving a combined factor of ×10⁹).

**Training schedule (operational):**
Since the paper uses Adam as the sole optimizer for this task (not L-BFGS), no warm-start phase is needed. Train with Adam for exactly 10,000 gradient steps at learning rate $10^{-3}$, batch size 200, full-batch over the 8000 training samples (160 trajectories × 50 observations). Each gradient step processes a mini-batch of 200 samples drawn from the training set.

## Build order

1. **Implement the two-body ODE system.** Write a function that, given the 8D state vector and parameters $m_1=m_2=g=1$, returns the 8D time-derivative vector using Hamilton's equations. This is the ground-truth dynamics. Without this, no data can be generated and no targets exist.

2. **Implement data generation.** Using the ODE from step 1, sample 1000 initial conditions (COM at origin, zero total momentum, $r \in [0.5, 1.5]$ uniform, circular-orbit velocities + Gaussian noise $\sigma=0.05$). Integrate each with `scipy.integrate.solve_ivp` (RK45, `rtol=1e-9`, `atol=1e-9`) to get 50 time steps per trajectory. Select 200 trajectories. Depends on step 1 for the RHS function.

3. **Compute analytic derivative targets.** For each of the 200×50 = 10,000 state observations, compute the true $(\dot{q}, \dot{p})$ analytically from the Hamiltonian. This gives the supervised targets. Depends on step 2 for the state observations.

4. **Split into train/test.** Perform an 80/20 split over trajectories (not individual time steps): 160 trajectories (8000 points) for training, 40 trajectories (2000 points) for testing. Depends on steps 2–3.

5. **Implement the baseline neural network.** A fully-connected network: input dim 8 → hidden 200 (tanh) → hidden 200 (tanh) → hidden 200 (tanh) → output dim 8. No weight decay. Depends on nothing from previous steps architecturally, but will be trained on step 4 data.

6. **Train the baseline model.** Use Adam optimizer, lr=$10^{-3}$, batch size 200, for 10,000 gradient steps. Loss is MSE between the network's 8D output and the analytic 8D derivative targets from step 3. Depends on steps 4 and 5.

7. **Evaluate test loss.** After training completes, compute the MSE loss on the 2000 test points (40 trajectories × 50 observations). This is the mean over all test samples and all 8 output dimensions of the squared difference between predicted and true derivatives. Depends on steps 4 and 6.

8. **Write out `candidate_result`.** Multiply the test MSE from step 7 by $10^9$. The resulting scalar is `candidate_result`. Specifically: `candidate_result = test_MSE × 1e9`, where `test_MSE` is the mean squared error (averaged over all 2000 test points and all 8 output dimensions) between the baseline network's predicted time derivatives and the analytic time derivatives on the held-out test set.

## Assumptions

- **Loss definition (mean vs. sum):** The paper says "L2 loss" and "L2 test loss." We assume this is the mean squared error (MSE) averaged over all test samples and all output dimensions, consistent with PyTorch's default `nn.MSELoss(reduction='mean')`. If it were a sum, the reported value would scale with dataset size, which is atypical.

- **Table scaling factor:** The table header states "All values are multiplied by 10³ unless noted otherwise" and the Task 4 row is annotated "(×10⁶)." We interpret this as the raw loss being multiplied by 10³ × 10⁶ = 10⁹ for display. The target claim confirms this: raw test loss × 10⁹ = 30.

- **Number of hidden layers:** The paper says "three layers, 200 hidden units." We interpret this as three hidden layers (each with 200 units and tanh activation), plus an input layer and an output layer, for a total of 5 linear transformations. An alternative reading is 3 total layers (input→hidden→output), but the phrasing "three layers, 200 hidden units" most naturally means three hidden layers in the context of this paper's code repository.

- **Trajectory selection from 1000 to 200:** The paper says "generate a dataset of 1000 near-circular, two-body trajectories" and then "We used fourth-order Runge-Kutta integration to find 200 trajectories of 50 observations each." We assume 200 trajectories are selected (or successfully integrated) from the 1000 initial conditions, possibly filtering out unstable ones.

- **Time span and spacing of 50 observations:** The paper does not explicitly state the total integration time or time spacing for the 50 observations per trajectory. We assume a total integration time that produces well-sampled near-circular orbits. A reasonable default is $T \approx 10$ to $25$ time units with uniform spacing, consistent with the figures showing time axes up to ~25.

- **Random seed and reproducibility:** No specific random seed is stated. The reported value includes a confidence interval (±0.1 in the ×10⁹ scale), implying multiple runs. We target the mean value.

- **Mini-batch sampling:** With 8000 training points and batch size 200, there are 40 batches per epoch. Over 10,000 gradient steps, this is 250 epochs. We assume standard random shuffling each epoch.

- **Circular orbit velocity formula:** For two equal masses $m=1$ orbiting their COM at distance $r/2$ each, the circular orbit speed is $v = \sqrt{g \cdot m / (2r)} = \sqrt{1/(2r)}$. The velocity is directed tangentially for each body.