## Equations / algorithm

**Task 4 (Two-body problem) — Baseline NN train loss.**

The baseline model is a fully-connected neural network that takes an 8-dimensional input vector (x₁, y₁, x₂, y₂, px₁, py₁, px₂, py₂) and directly outputs an 8-dimensional vector of time derivatives (dx₁/dt, dy₁/dt, dx₂/dt, dy₂/dt, dpx₁/dt, dpy₁/dt, dpx₂/dt, dpy₂/dt).

**Architecture:** 3 fully-connected layers, 200 hidden units per layer, tanh activations. Input dim = 8, output dim = 8.

**Loss (L2 / MSE over all training examples):**

L_baseline = (1/N) Σᵢ ‖ f_θ(qᵢ, pᵢ) − (∂q/∂t, ∂p/∂t)ᵢ ‖²

where N is the total number of training observations, f_θ is the baseline network, and the targets are analytic time derivatives computed from the true two-body Hamiltonian dynamics.

**Data generation:**
- Hamiltonian: H = |p_CM|²/(m₁+m₂) + (|p₁|²+|p₂|²)/(2μ) + g·m₁·m₂/|q₁−q₂|, with m₁ = m₂ = g = 1, p_CM = 0.
- Generate 1000 near-circular two-body trajectories. Initialize each with center of mass at origin, total momentum zero, radius r = ‖q₂−q₁‖ uniform in [0.5, 1.5]. Initial velocities set for perfectly circular orbits, then perturbed with Gaussian noise scaled by σ² = 0.05.
- Integrate using 4th-order Runge-Kutta (scipy.integrate.solve_ivp, rtol=1e-9) to produce 200 trajectories of 50 observations each.
- 80/20 train/test split over trajectories → 160 train trajectories, 40 test trajectories → 8000 training observations.

**Training:**
- Optimizer: Adam, learning rate 10⁻³.
- Batch size: 200.
- Total gradient steps: 10,000.
- No weight decay for Task 4.
- Full-batch is NOT used here (batch size 200 < 8000 training points), so no L-BFGS warm-start mandate applies.

**Metric reported in Table 1:**

Table 1 caption states: "All values are multiplied by 10³ unless noted otherwise." The Task 4 row carries the additional annotation "(×10⁶)". This means the tabulated entry equals raw_loss × 10⁶. The baseline train loss entry for Task 4 is 33 ± 1.

Therefore: **candidate_result = raw_L2_train_loss × 10⁶**, where raw_L2_train_loss is the mean squared error of the baseline network's predictions over the full training set after 10,000 Adam steps.

## Build order

1. **Implement the two-body ODE system.** Write the equations of motion derived from H with m₁=m₂=g=1, p_CM=0. Given state (x₁,y₁,x₂,y₂,px₁,py₁,px₂,py₂), compute the 8 time-derivatives analytically. This step must be correct before any data can be generated; skipping it means no ground-truth targets exist.

2. **Generate the dataset.** Sample 1000 initial conditions as described (r uniform in [0.5,1.5], circular-orbit velocities + Gaussian noise σ²=0.05). Integrate each with RK4 (solve_ivp, rtol=1e-9) for 50 time steps. Select 200 trajectories. Compute analytic time-derivative targets at every observation. Without step 1's ODE right-hand side, integration and target computation are impossible.

3. **Split into train/test.** Perform an 80/20 split over trajectories (160 train, 40 test). Flatten to get 8000 training observations of dimension 8 (input) and 8 (target). This depends on step 2 producing exactly 200 trajectories × 50 observations.

4. **Build and train the baseline NN.** Construct a 3-layer fully-connected network (8→200→200→8) with tanh activations. Train with Adam (lr=1e-3), batch size 200, for 10,000 gradient steps, minimizing MSE between network output and the analytic derivative targets. No weight decay. This depends on step 3 for the training tensors.

5. **Compute and report the final scalar.** After training completes (10,000 steps), evaluate the L2 (MSE) loss over the entire training set (all 8000 observations). Multiply this raw scalar by 10⁶. Write the result as `candidate_result`. Concretely: candidate_result = (1/8000) Σᵢ ‖f_θ(xᵢ) − ẋᵢ‖² × 10⁶, where the sum is over all training observations and ‖·‖² is the squared Euclidean norm in ℝ⁸. This is the value that appears in the "Baseline" column of the Task 4 row in Table 1.

## Assumptions

- **Table scaling factor is ×10⁶, not ×10⁹.** The target claim text mentions "multiplied by 10⁹ equals 33," but Table 1's own annotation for Task 4 reads "(×10⁶)" and the caption says "All values are multiplied by 10³ unless noted otherwise." The ×10⁶ annotation overrides the default ×10³. Therefore the raw loss is 33×10⁻⁶ = 3.3×10⁻⁵, and the implementation must multiply by 10⁶ to recover the tabulated value 33. The acceptance expected value of 33.0 is consistent with this reading.

- **Loss is MSE (mean over all training samples and all 8 output dimensions).** The paper says "L2 train loss" and the models are trained with an L2 objective. We interpret this as mean squared error averaged over all N=8000 training observations, where each observation contributes the squared Euclidean norm of the 8-dimensional residual, divided by N.

- **Number of training observations is 8000 (160 trajectories × 50 steps).** The paper states 200 trajectories with 80/20 split over trajectories.

- **Time-derivative targets are analytic.** The paper states "Where possible, we used analytic time derivatives as the targets." For the two-body problem with known Hamiltonian, analytic derivatives are available.

- **The reported value 33±1 is an average over multiple random seeds.** The ±1 indicates variability across runs. A single run should land within this range. We do not average over seeds unless the implementation chooses to; a single well-trained run should suffice given the tolerance.

- **No weight decay.** Appendix B explicitly states: "We did not use weight decay on this task."

- **Training uses Adam for all 10,000 steps.** Section 4.1 says the training procedure is "identical to those described in Section 3 except this time we trained for 10,000 gradient steps and used a batch size of 200." Section 3.1 specifies Adam with lr=10⁻³. No L-BFGS or second-order optimizer is mentioned for this task.