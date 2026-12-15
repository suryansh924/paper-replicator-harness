## Equations / algorithm

### Three-body Hamiltonian

The three-body gravitational system has 6 position coordinates and 6 momentum coordinates (12-dimensional state). With gravitational constant g = 1 and masses m₁ = m₂ = m₃ = 1, the true Hamiltonian is:

$$H_{\text{true}}(\mathbf{q}, \mathbf{p}) = \sum_{i=1}^{3} \frac{|\mathbf{p}_i|^2}{2 m_i} - \sum_{i<j} \frac{g \, m_i \, m_j}{|\mathbf{q}_i - \mathbf{q}_j|}$$

where each **q**_i ∈ ℝ² and each **p**_i ∈ ℝ².

### HNN architecture and loss

The HNN is a fully-connected neural network with:
- Input: 12-dimensional state vector (q₁ₓ, q₁ᵧ, q₂ₓ, q₂ᵧ, q₃ₓ, q₃ᵧ, p₁ₓ, p₁ᵧ, p₂ₓ, p₂ᵧ, p₃ₓ, p₃ᵧ)
- 3 hidden layers, each with 200 units
- tanh activations on all hidden layers
- Output: single scalar H_θ(q, p)

The HNN loss (Equation 3 from the paper):

$$\mathcal{L}_{\text{HNN}} = \left\| \frac{\partial H_\theta}{\partial \mathbf{p}} - \frac{\partial \mathbf{q}}{\partial t} \right\|^2 + \left\| \frac{\partial H_\theta}{\partial \mathbf{q}} + \frac{\partial \mathbf{p}}{\partial t} \right\|^2$$

Time derivatives ∂q/∂t and ∂p/∂t are computed analytically from the true Hamiltonian equations of motion.

### Data generation

Generate 1000 three-body trajectories following the two-body protocol (Section 4.1) adapted to three bodies:
- Initialize with center of mass at origin, total momentum zero
- Choose initial configurations with pairwise separations in a range analogous to [0.5, 1.5] (see Assumptions)
- Set initial velocities for quasi-circular/stable orbits, then add Gaussian noise scaled by σ² = 0.05
- Integrate each trajectory using 4th-order Runge-Kutta to obtain 50 observations per trajectory
- Perform 80/20 train/test split over trajectories (800 train, 200 test)

### Training

- Optimizer: Adam with learning rate 10⁻³
- Batch size: 200
- Training steps: 10,000 gradient steps
- No weight decay (as stated for the two-body task; three-body uses same setup)
- Full-batch within each mini-batch of 200 samples

Since the paper uses Adam (a first-order optimizer) for 10,000 steps and does not mention L-BFGS or any second-order optimizer for this task, no warm-start schedule is needed. Train with Adam for exactly 10,000 steps.

### Energy MSE evaluation

After training, evaluate the energy MSE metric:
1. Select test trajectories (or random test points from test trajectories).
2. For each test trajectory, integrate the trained HNN's dynamics using Hamilton's equations:
   $$\frac{d\mathbf{q}}{dt} = \frac{\partial H_\theta}{\partial \mathbf{p}}, \quad \frac{d\mathbf{p}}{dt} = -\frac{\partial H_\theta}{\partial \mathbf{q}}$$
3. Use `scipy.integrate.solve_ivp` with method='RK45' (4th-order Runge-Kutta) and error tolerance (rtol and atol) set to 10⁻⁹.
4. Integrate over the same time span as the test trajectory (50 observations × dt).
5. At each time step, compute H_θ(q_t, p_t) from the HNN and H_true(q_t, p_t) from the analytic Hamiltonian.
6. Compute MSE between the HNN-predicted energy and the true energy across all test trajectories and all time steps:
   $$\text{Energy MSE} = \frac{1}{N} \sum_{i=1}^{N} \left( H_\theta(\mathbf{q}_i, \mathbf{p}_i) - H_{\text{true}}(\mathbf{q}_i, \mathbf{p}_i) \right)^2$$
   where N is the total number of evaluation points across all test trajectories.
7. Multiply the result by 10² to get the reported value.

The paper reports this metric with confidence intervals (±3), suggesting multiple random seeds were used. Train and evaluate with multiple seeds (e.g., 5–10) and report the mean.

## Build order

1. **Implement the true three-body Hamiltonian and its analytic derivatives.** Write functions for H_true(q, p), ∂H_true/∂q, and ∂H_true/∂p for three bodies in 2D with g=1, m₁=m₂=m₃=1. This is the foundation; without correct analytic derivatives, neither data generation nor evaluation is possible.

2. **Generate the three-body dataset.** Using the analytic derivatives from step 1, initialize 1000 three-body configurations (center of mass zero, total momentum zero, separations in [0.5, 1.5], near-circular velocities + Gaussian noise σ²=0.05). Integrate each with RK4 for 50 time steps. Compute analytic time derivatives at each observation. Split 80/20 into train/test by trajectory. Depends on step 1 for the equations of motion.

3. **Build the HNN model.** Construct a fully-connected network: input dim 12 → 200 → 200 → 200 → 1, with tanh activations. Implement the symplectic gradient computation (∂H_θ/∂p, ∂H_θ/∂q) via automatic differentiation. Depends on knowing the input dimensionality from step 2.

4. **Implement the HNN training loop.** Use Adam optimizer, lr=10⁻³, batch_size=200, train for 10,000 steps. Loss is Equation 3: MSE between symplectic gradient of H_θ and the analytic time derivatives from the dataset. Depends on steps 2 (data) and 3 (model).

5. **Implement the energy MSE evaluation.** After training, integrate the HNN dynamics on test trajectories using `scipy.integrate.solve_ivp` with RK45 and tolerance 10⁻⁹. At each integrated time step, compute H_θ and H_true. Compute MSE over all test points. Multiply by 10². Depends on steps 1 (true Hamiltonian), 3 (trained model), and 4 (training complete).

6. **Repeat over multiple random seeds and average.** Run steps 2–5 for multiple seeds (the paper reports ±3 confidence interval). Compute the mean of (Energy MSE × 10²) across seeds. The final `candidate_result` is: **the mean, over random seeds, of the MSE between the HNN-predicted Hamiltonian value H_θ(q_i, p_i) and the true analytic Hamiltonian value H_true(q_i, p_i), computed at all time points of all integrated test trajectories, multiplied by 10²**. This is a single scalar.

## Assumptions

- The three-body problem uses three point masses in 2D (6 position + 6 momentum = 12 state dimensions), with g = 1 and m₁ = m₂ = m₃ = 1, by direct analogy to the two-body setup in Section 4.
- The dataset generation follows the same protocol as the two-body problem: 1000 trajectories, 50 observations each, 80/20 train/test split, initial velocities for near-circular orbits with Gaussian noise σ² = 0.05, RK4 integration.
- The initial separation range for the three-body problem is [0.5, 1.5] (same as two-body), interpreted as pairwise distances or the radius of an equilateral-triangle configuration.
- The training uses Adam (not L-BFGS) for 10,000 steps with batch size 200 and learning rate 10⁻³, identical to the two-body task. No weight decay is applied.
- The network architecture is 3 hidden layers × 200 units with tanh activations, same as all other tasks.
- The energy MSE is computed by integrating the HNN dynamics over the full test trajectory time span and comparing H_θ to H_true at each time point.
- The integration for evaluation uses scipy.integrate.solve_ivp with RK45 and tolerance 10⁻⁹.
- The reported value includes a ±3 confidence interval, implying multiple random seeds; we average over seeds.
- The time step dt between the 50 observations is not explicitly stated; we assume it is chosen to produce stable, near-periodic orbits (e.g., dt ≈ 0.1 giving total time T ≈ 5, analogous to figures showing integration to t ≈ 25 for two-body).