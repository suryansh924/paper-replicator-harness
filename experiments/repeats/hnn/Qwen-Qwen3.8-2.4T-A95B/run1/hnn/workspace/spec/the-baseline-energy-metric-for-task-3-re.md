## Equations / algorithm

### Task 3: Real Pendulum — Baseline Energy Metric

**Data source.** The dataset is the single real-pendulum trajectory from Schmidt & Lipson (2009, *Science* 324(5923):81–85), consisting of paired (q, p) readings. The first 4/5 of the trajectory (by time index) is the training set; the last 1/5 is the test set.

**Baseline model architecture.**
- Input: 2-dimensional vector (q, p).
- Output: 2-dimensional vector (dq/dt, dp/dt) predicted directly.
- Three fully-connected layers, 200 hidden units per layer, tanh activations.
- Weight decay: 10⁻⁴.

**Training.**
- Optimizer: Adam, learning rate 10⁻³.
- Batch size: total number of training examples (full-batch).
- Number of gradient steps: 2000.
- Loss: L2 (mean squared error) between predicted (dq/dt, dp/dt) and target derivatives.
- Target derivatives: finite-difference approximations computed from the (q, p) data (analytic derivatives are not available for real data).

**Energy metric computation.**
1. Select a random test-set point (q₀, p₀) as the initial condition.
2. Integrate the trained baseline model forward in time using `scipy.integrate.solve_ivp` with method `'RK45'` (fourth-order Runge-Kutta) and error tolerance `rtol=1e-9, atol=1e-9`. The integration time span covers the duration of the test-set portion of the trajectory.
3. Simultaneously obtain the ground-truth trajectory over the same time span (the actual test-set data points, or the ground-truth continuation).
4. Compute the total energy at each time step for both the model-predicted trajectory and the ground-truth trajectory using the pendulum Hamiltonian (Equation 5 with m = l = 1):

   H(q, p) = g(1 − cos q) + p²/2

   where g is the gravitational acceleration constant for the real pendulum.
5. Compute the Mean Squared Error (MSE) between the model's predicted total energy sequence and the ground-truth total energy sequence over all integration time steps:

   Energy MSE = (1/T) Σₜ [H_model(qₜ, pₜ) − H_true(qₜ, pₜ)]²

6. The reported value in Table 1 is this MSE multiplied by 10³.

**Averaging over seeds.** The paper reports "390 ± 7", indicating the experiment was run over multiple random seeds (the ± suggests roughly 10 seeds based on Appendix B figures). The central value 390 is the mean of 10³ × Energy MSE across seeds.

## Build order

1. **Obtain the real pendulum dataset.** Download or reconstruct the (q, p) trajectory from Schmidt & Lipson (2009). This is the single-trajectory dataset. If the exact data file is unavailable, use the publicly released data from the HNN paper's GitHub repository (github.com/greydanus/hamiltonian-nn). Without this data, no subsequent step can proceed.

2. **Split into train/test.** Partition the trajectory: first 4/5 of time-indexed points → training set; last 1/5 → test set. This split is critical because the energy metric is evaluated on the test portion. Skipping this or using a different split changes the distribution mismatch the model faces.

3. **Compute finite-difference time derivatives.** For each consecutive pair of training points, compute (dq/dt, dp/dt) via finite differences: (q_{i+1} − q_i)/Δt and (p_{i+1} − p_i)/Δt, where Δt is the time spacing between observations. These serve as training targets. Without these targets the baseline cannot be trained.

4. **Build the baseline neural network.** Construct a fully-connected network: input dim 2 → hidden 200 (tanh) → hidden 200 (tanh) → output dim 2. Apply L2 weight decay of 10⁻⁴ to all weights. This depends on knowing the input/output dimensionality from steps 1–3.

5. **Train the baseline model.** Use Adam optimizer with lr = 10⁻³, full-batch (all training examples per step), for exactly 2000 gradient steps. The loss is MSE between the network's predicted (dq/dt, dp/dt) and the finite-difference targets from step 3. Training must complete before integration can begin.

6. **Integrate the trained model forward.** Starting from a randomly chosen test-set point (q₀, p₀), integrate the baseline model's predicted dynamics using `scipy.integrate.solve_ivp` with `method='RK45'`, `rtol=1e-9`, `atol=1e-9`, over the time span corresponding to the test-set portion of the trajectory. Also record the ground-truth (q, p) values at matching time points. This step depends on the trained model from step 5 and the test set from step 2.

7. **Compute total energy sequences.** For both the model-predicted trajectory and the ground-truth trajectory, evaluate H(q, p) = g(1 − cos q) + p²/2 at every time step. The value of g must be consistent between model and ground-truth energy computations. This depends on the integrated trajectories from step 6.

8. **Compute the energy MSE.** Calculate MSE = (1/T) Σₜ [H_model(t) − H_true(t)]² over all T time steps in the integration window. This is the raw energy metric.

9. **Repeat over multiple random seeds.** Repeat steps 4–8 for 10 different random initializations/seeds. Average the energy MSE values across seeds to get the mean energy MSE.

10. **Write out the final scalar.** The `candidate_result` is: **10³ times the mean (over seeds) of the MSE between the baseline model's predicted total energy H_model(qₜ, pₜ) = g(1 − cos qₜ) + pₜ²/2 and the ground-truth total energy H_true(qₜ, pₜ) = g(1 − cos qₜ) + pₜ²/2, computed over the RK45-integrated test-set time span, where the baseline is a 3-layer tanh network trained with Adam for 2000 full-batch steps.** This is the single scalar that appears in the "Baseline Energy" column for Task 3 in Table 1.

## Assumptions

- **Gravitational constant g for the real pendulum.** The paper does not explicitly state the value of g used for Task 3's energy computation. We assume g = 9.8 m/s² (standard Earth gravity), consistent with a real physical pendulum. For Task 2 (ideal pendulum), the paper explicitly sets g = 3, but Task 3 uses real data where g should reflect the actual gravitational acceleration. The energy formula H = g(1 − cos q) + p²/2 (with m = l = 1) is used for both model and ground-truth energy, so the exact value of g affects the absolute energy values but the MSE between model and ground-truth energies depends on how well the model tracks the true trajectory.

- **Number of random seeds.** The paper reports "390 ± 7" but does not state the number of seeds. Based on Appendix B (Figure B.2 shows seeds 0–11 for the two-body problem), we assume 10 seeds for Task 3 as well.

- **Integration time span for the energy metric.** The paper says "integrated our models according to Equation 1 starting from a random test point" but does not specify the exact end time. We assume the integration covers the full time span of the test-set portion (last 1/5 of the trajectory).

- **Finite-difference scheme for time derivatives.** The paper states "we calculated finite difference approximations" but does not specify the order (forward, central, etc.) or whether boundary points use one-sided differences. We assume simple forward differences: (x_{i+1} − x_i)/Δt for interior points.

- **Random test point selection.** The paper says "starting from a random test point" but does not specify the distribution. We assume uniform random selection from the test-set points.

- **Data file specifics.** The exact (q, p) values and time spacing Δt from the Schmidt & Lipson dataset are not reproduced in the paper. We assume the data is obtained from the HNN paper's public GitHub repository.

- **Training schedule uses Adam only (no L-BFGS warm-start needed).** The paper explicitly states Adam optimizer with lr=10⁻³ for 2000 steps for Tasks 1–3. No second-order optimizer is mentioned, so no warm-start schedule is required.