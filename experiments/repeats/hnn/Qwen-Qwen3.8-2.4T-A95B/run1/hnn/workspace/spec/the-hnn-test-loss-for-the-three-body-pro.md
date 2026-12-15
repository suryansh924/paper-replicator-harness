## Equations / algorithm

### Three-body problem setup

Simulate the gravitational three-body problem with three point masses $m_1 = m_2 = m_3 = 1$ and gravitational constant $g = 1$. The state vector is $(q_1, q_2, q_3, p_1, p_2, p_3)$ where each $q_i, p_i \in \mathbb{R}^2$ (x and y coordinates), giving 12 degrees of freedom. The Hamiltonian is:

$$H = \sum_{i=1}^{3} \frac{|p_i|^2}{2m_i} - g \sum_{i<j} \frac{m_i m_j}{|q_i - q_j|}$$

Hamilton's equations of motion:
$$\frac{dq_i}{dt} = \frac{\partial H}{\partial p_i} = \frac{p_i}{m_i}, \qquad \frac{dp_i}{dt} = -\frac{\partial H}{\partial q_i} = -g \sum_{j \neq i} \frac{m_i m_j (q_i - q_j)}{|q_i - q_j|^3}$$

### Dataset generation

1. Initialize trajectories with center of mass at the origin and total momentum zero.
2. Choose initial positions and velocities to produce near-circular or bounded orbits. Add Gaussian noise to initial velocities with standard deviation $\sigma^2 = 0.05$ (following the two-body protocol in Section 4.1).
3. Integrate each trajectory using 4th-order Runge-Kutta (`scipy.integrate.solve_ivp` with `method='RK45'` or explicit RK4, error tolerance $10^{-9}$) to obtain 50 observations per trajectory.
4. Generate 1000 trajectories total.
5. Perform an 80/20% train/test split over trajectories (800 train, 200 test).
6. Compute analytic time derivatives $\partial q/\partial t$ and $\partial p/\partial t$ from the Hamiltonian equations as targets.

### HNN model architecture

- Input: 12-dimensional state vector $(q_1, q_2, q_3, p_1, p_2, p_3)$
- Output: scalar $H_\theta(q, p)$
- Architecture: 3 fully-connected layers, 200 hidden units per layer, `tanh` activations
- No weight decay (following the two-body task protocol in Appendix B)

### HNN loss function

$$L_{\text{HNN}} = \left\| \frac{\partial H_\theta}{\partial p} - \frac{\partial q}{\partial t} \right\|^2 + \left\| \frac{\partial H_\theta}{\partial q} + \frac{\partial p}{\partial t} \right\|^2$$

where the partial derivatives of $H_\theta$ are computed via automatic differentiation (in-graph gradients).

### Training procedure

- Optimizer: Adam with learning rate $10^{-3}$
- Batch size: 200
- Total gradient steps: 10,000
- Full training on the training set; evaluate L2 loss on the held-out test set after training.

**Operational training schedule (warm-start + convergence):**

Since the paper states Adam with 10,000 steps and does not mention L-BFGS or a secondary optimizer for this task, use Adam alone for all 10,000 steps. However, to ensure convergence off the initialization plateau with a tanh network and second-derivative-through-the-graph loss:

(a) **Warm-start phase**: Run the first 2,000 Adam steps at learning rate $10^{-3}$ with no learning-rate schedule. This moves parameters off the flat initialization region.

(b) **Main training phase**: Continue Adam for the remaining 8,000 steps at learning rate $10^{-3}$. Monitor the training loss; if after 10,000 total steps the loss has not plateaued (relative change > $10^{-6}$ over the last 500 steps), continue for up to an additional 5,000 steps.

(c) **Convergence criterion**: Stop when the relative change in training loss over 500 consecutive steps is below $10^{-6}$, or when 15,000 total steps have been reached.

### Test loss computation

After training, compute the HNN loss (Equation 3 above) on the test set. The reported value is the mean L2 loss over all test examples. The paper multiplies this value by $10^2$ for display in Table 2.

### Final scalar

The `candidate_result` is: **(mean HNN L2 test loss over the test set) × 10²**.

## Build order

1. **Implement the three-body ODE system.** Write the Hamiltonian equations of motion for three bodies with $m_i = 1$, $g = 1$ in 2D. This is the foundation; without correct dynamics, no dataset can be generated. Verify by checking energy conservation of the integrator to $< 10^{-9}$ over a short trajectory.

2. **Generate the dataset.** Using the ODE from step 1, integrate 1000 trajectories of 50 time-steps each via RK45 in `scipy.integrate.solve_ivp` with `rtol=1e-9, atol=1e-9`. Initialize with zero center-of-mass, zero total momentum, and add Gaussian velocity noise $\sigma^2 = 0.05$. Compute analytic derivatives at each observation. Split 80/20 over trajectories into train (800) and test (200). Depends on step 1 for the RHS function.

3. **Build the HNN model.** Construct a 3-layer fully-connected network (input dim 12 → 200 → 200 → 1) with tanh activations. Implement the forward pass to output scalar $H_\theta$, then compute $\partial H_\theta / \partial q$ and $\partial H_\theta / \partial p$ via autograd. Depends on step 2 for knowing the input/output dimensions.

4. **Implement the HNN loss.** Using the autograd derivatives from step 3 and the analytic time-derivative targets from step 2, compute $L_{\text{HNN}}$ as the sum of squared differences per Equation 3. Depends on steps 2 and 3.

5. **Train the model.** Run Adam (lr = $10^{-3}$, batch size = 200) for 10,000 gradient steps on the training set. Apply the warm-start/convergence schedule described above. Depends on steps 2–4.

6. **Evaluate test loss and produce the final scalar.** After training converges, compute the mean HNN L2 loss on the 200 held-out test trajectories (all 50 observations each, i.e., 10,000 test points). Multiply this mean loss by $10^2$. Write out this single scalar as `candidate_result`. Specifically: `candidate_result = mean_over_test_points( ||dH/dp - dq/dt||² + ||dH/dq + dp/dt||² ) × 100`. Depends on step 5 for the trained weights and step 2 for the test split.

## Assumptions

- **Three-body initialization protocol**: The paper does not explicitly describe the three-body dataset generation. We assume it mirrors the two-body protocol (Section 4.1): near-circular orbits, zero COM, zero total momentum, velocity noise $\sigma^2 = 0.05$, 1000 trajectories of 50 observations, 80/20 split. This is supported by the paper's statement that "we ran the same set of experiments on the chaotic three-body problem."

- **No weight decay**: The paper states no weight decay was used for the two-body task (Appendix B). We assume the same for three-body since it is described as the "same set of experiments."

- **Training steps and batch size**: We assume 10,000 gradient steps and batch size 200, identical to the two-body task, since the paper says the same experiments were run.

- **Optimizer is Adam only**: The paper states Adam with lr $10^{-3}$ for all tasks in Sections 3.1 and 4.1. No L-BFGS is mentioned. The warm-start phase described is simply the first portion of the Adam run to ensure the network escapes the initialization plateau; it does not introduce a second optimizer.

- **Number of trajectories and observations**: Assumed 1000 trajectories × 50 observations, matching the two-body setup. The paper does not state these explicitly for the three-body problem.

- **Test loss is mean over all test points**: The L2 test loss is computed as the mean of the per-point HNN loss over all test observations (200 trajectories × 50 points = 10,000 points). This follows standard practice and the paper's description of logging "L2 test loss."

- **Time span of integration**: Not explicitly stated for three-body. We assume a total integration time that yields 50 evenly-spaced observations, with a time span chosen to produce bounded but non-trivially-dynamic orbits (e.g., $t \in [0, 25]$ with $\Delta t = 0.5$), consistent with the two-body figures showing integration up to $t = 50$.

- **Random seed**: Not stated. Results will vary across seeds; the paper reports confidence intervals (±48), indicating substantial variance. Any single seed may not reproduce the central value exactly.