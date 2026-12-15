## Equations / algorithm

### Two-body Hamiltonian

The system has two point masses with positions **q**₁, **q**₂ ∈ ℝ² and momenta **p**₁, **p**₂ ∈ ℝ². With m₁ = m₂ = g = 1 and center-of-mass momentum **p**_CM = **0**, the Hamiltonian reduces to:

$$H = \frac{|\mathbf{p}_1|^2 + |\mathbf{p}_2|^2}{2\mu} + \frac{g\,m_1 m_2}{|\mathbf{q}_1 - \mathbf{q}_2|}$$

where μ = m₁m₂/(m₁+m₂) = 1/2 is the reduced mass. The state vector is (q₁ₓ, q₁ᵧ, q₂ₓ, q₂ᵧ, p₁ₓ, p₁ᵧ, p₂ₓ, p₂ᵧ) ∈ ℝ⁸.

Hamilton's equations give the dynamics:
$$\dot{q}_i = \frac{\partial H}{\partial p_i}, \quad \dot{p}_i = -\frac{\partial H}{\partial q_i}$$

### HNN architecture and loss

The HNN is a fully-connected network: input dim 8 → 200 units (tanh) → 200 units (tanh) → 200 units (tanh) → output dim 1 (scalar H_θ). Three hidden layers, 200 hidden units each, tanh activations throughout.

The training loss (Equation 3) is:
$$\mathcal{L}_{HNN} = \left\|\frac{\partial H_\theta}{\partial \mathbf{p}} - \frac{\partial \mathbf{q}}{\partial t}\right\|^2 + \left\|\frac{\partial H_\theta}{\partial \mathbf{q}} + \frac{\partial \mathbf{p}}{\partial t}\right\|^2$$

where ∂H_θ/∂p and ∂H_θ/∂q are computed via in-graph (automatic) differentiation of the scalar output with respect to the input coordinates.

### Data generation

1. Generate 1000 candidate initial conditions: center of mass at origin, total momentum zero, radius r = ‖**q**₂ − **q**₁‖ sampled uniformly in [0.5, 1.5]. Initial velocities set for perfectly circular orbits, then perturbed with Gaussian noise scaled by σ² = 0.05.
2. Integrate each trajectory using 4th-order Runge-Kutta (scipy.integrate.solve_ivp, method='RK45' or 'RK4' with rtol=atol=1e-9) to produce 50 observations per trajectory.
3. Keep 200 trajectories. Perform an 80/20 train/test split over trajectories (160 train, 40 test).
4. Compute analytic time derivatives (∂q/∂t, ∂p/∂t) as targets from the true Hamiltonian equations.

### Training

- Optimizer: Adam, learning rate 10⁻³.
- Batch size: 200.
- Number of gradient steps: 10,000.
- No weight decay (Appendix B confirms weight decay was not used for Task 4).
- Full-batch within each mini-batch of 200 samples drawn from the 160×50 = 8000 training points.

### Energy metric evaluation

After training, evaluate the energy MSE metric:
1. Select a random test-set initial condition (q₀, p₀).
2. Integrate the trained HNN's dynamics (using Equation 2 with the learned H_θ) forward in time using scipy.integrate.solve_ivp with RK45 and error tolerance 10⁻⁹, over the same time span as the test trajectory (50 observations).
3. Simultaneously integrate the ground-truth dynamics from the same initial condition.
4. At each of the 50 time steps, compute the true total energy H_true(q(t), p(t)) and the HNN-predicted energy H_θ(q_θ(t), p_θ(t)).
5. Compute MSE between the vector of true energies and the vector of HNN-predicted energies across all time steps.
6. Repeat over multiple random seeds (the paper reports mean ± std over seeds, e.g. 39 ± 5).

### Reported scalar

The paper's Table 1 annotates the Task 4 row with **(×10⁶)**, meaning every value in that row (train loss, test loss, energy) is the raw quantity multiplied by 10⁶. The HNN energy metric entry reads **39 ± 5**. Therefore:

$$\text{candidate\_result} = \text{MSE}_{\text{energy}} \times 10^6$$

where MSE_energy is the raw mean-squared-error between true and HNN-predicted total energy over the integration horizon.

## Build order

1. **Implement the true two-body Hamiltonian and its analytic derivatives.** Write H(q,p), ∂H/∂q, ∂H/∂p for m₁=m₂=g=1, μ=1/2, p_CM=0. This is the ground-truth oracle; everything downstream depends on it.

2. **Implement the data-generation pipeline.** Using the Hamiltonian from step 1, sample 1000 initial conditions (COM=0, total momentum=0, r∈[0.5,1.5], circular-orbit velocities + Gaussian noise σ²=0.05), integrate with RK45 (tol 1e-9) to get 50 observations per trajectory, select 200 trajectories, split 80/20 into train (160 traj × 50 = 8000 points) and test (40 traj × 50 = 2000 points). Compute analytic time-derivative targets. Without this dataset the network cannot be trained.

3. **Implement the HNN forward pass and loss.** Build a 3-hidden-layer, 200-unit, tanh MLP mapping ℝ⁸→ℝ. Compute ∂H_θ/∂q and ∂H_θ/∂p via autograd. Form the loss from Equation 3. This depends on step 2 for the training data and targets.

4. **Train the HNN.** Use Adam (lr=1e-3), batch size 200, for 10,000 gradient steps. No weight decay. Because the paper uses Adam (a first-order optimizer) as its sole optimizer for this task, no L-BFGS warm-start schedule is needed. Training depends on steps 2 and 3.

5. **Implement the energy-metric evaluation.** From a random test-set initial condition, integrate both the trained HNN dynamics (symplectic gradient of H_θ) and the true dynamics forward using solve_ivp RK45 with tol=1e-9 over the trajectory time span. At each of the 50 time points, record H_true and H_θ. Compute MSE between these two energy vectors. This depends on steps 1 (true energy), 2 (test initial conditions), and 4 (trained model).

6. **Aggregate over seeds and compute the final scalar.** Repeat steps 2–5 over multiple random seeds (the paper reports mean ± std; use at least 5 seeds). Average the per-seed energy MSE values. Multiply the mean raw energy MSE by **10⁶**. Write out this single scalar as `candidate_result`: the mean (over seeds) of the per-seed MSE between the true total energy and the HNN-predicted energy evaluated along an integrated test trajectory, multiplied by 10⁶.

## Assumptions

- **Scaling factor is ×10⁶, not ×10³.** The Table 1 row for Task 4 is explicitly annotated "(×10⁶)". The general table caption says "All values are multiplied by 10³ unless noted otherwise." The "(×10⁶)" annotation overrides the default for this row. Therefore the raw energy MSE is multiplied by 10⁶ to produce the reported value of 39.

- **Optimizer is Adam only (no L-BFGS).** The paper states Adam with lr=1e-3 for all tasks. Section 4.1 says the training procedure is "identical to those described in Section 3 except this time we trained for 10,000 gradient steps and used a batch size of 200." No second-order optimizer is mentioned, so no warm-start schedule is required.

- **Integration time span for energy evaluation.** The paper does not state the exact time span for the energy-metric integration. We assume it matches the trajectory length used in data generation (50 observations). The time step between observations is determined by the RK45 integrator's adaptive stepping over whatever total time produces 50 output points; we assume the total integration time is chosen so that 50 evenly-spaced outputs are produced (e.g., t ∈ [0, T] with 50 evaluation points).

- **Number of seeds for the reported mean.** The paper reports 39 ± 5 but does not state how many seeds were used. Appendix Figure B.2 shows 12 random seeds (0–11) for the two-body task. We assume 12 seeds.

- **Energy MSE is computed between H_true evaluated on the true trajectory and H_θ evaluated on the HNN-integrated trajectory.** The paper says "we integrated our models according to Equation 1 starting from a random test point. Then we used MSE to measure how much a given model's dynamics diverged from the ground truth." We interpret this as: integrate the model forward, at each time step compute H_θ(q_model(t), p_model(t)) and H_true(q_true(t), p_true(t)), then MSE between these two energy time-series.

- **No noise added to test trajectories for energy evaluation.** Noise (σ²=0.05) was added to initial velocities during data generation. The energy metric evaluation integrates from a clean test initial condition without additional noise.

- **Weight decay is zero for Task 4.** Appendix B explicitly states: "We did not use weight decay on this task."