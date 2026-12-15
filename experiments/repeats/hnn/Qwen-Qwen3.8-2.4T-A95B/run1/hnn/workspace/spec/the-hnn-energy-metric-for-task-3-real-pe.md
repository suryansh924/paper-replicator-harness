## Equations / algorithm

### Model architecture
- Fully-connected neural network: input layer (2 units: q, p) → hidden layer 1 (200 units, tanh) → hidden layer 2 (200 units, tanh) → hidden layer 3 (200 units, tanh) → output layer (1 unit, linear). This is described as "three layers, 200 hidden units, and tanh activations."
- The network outputs a scalar H_θ(q, p).

### HNN loss (Equation 3)
Given a batch of observations (q_i, p_i, dq/dt_i, dp/dt_i):

L_HNN = ‖∂H_θ/∂p − dq/dt‖² + ‖∂H_θ/∂q + dp/dt‖²

where the partial derivatives are computed via automatic differentiation through the network.

### Training procedure
- Optimizer: Adam with learning rate 10⁻³.
- Batch size: full batch (all training examples per step).
- Number of gradient steps: 2000.
- Weight decay: 10⁻⁴ (L2 regularization on weights).
- The paper does not specify a warm-start or multi-phase schedule; Adam is used for all 2000 steps.

### Data: Task 3 (Real Pendulum)
- Source: single trajectory of position and momentum readings from a real pendulum, obtained from the dataset of Schmidt & Lipson (Science, 2009). The data is available at the paper's code repository (github.com/greydanus/hamiltonian-nn) or from the Eureqa/Science paper supplementary materials.
- Train/test split: first 4/5 of the trajectory for training, last 1/5 for testing (temporal split, not random).
- Time derivatives (dq/dt, dp/dt): computed via finite-difference approximation from adjacent observations (since analytic derivatives are unavailable for real data).
- No additional noise is injected (the data is already noisy from real measurements).

### Energy metric computation
1. Select a random test point (q₀, p₀) from the test set.
2. Integrate the trained HNN's dynamics forward in time using Hamilton's equations:
   - dq/dt = ∂H_θ/∂p
   - dp/dt = −∂H_θ/∂q
   using `scipy.integrate.solve_ivp` with method='RK45' (fourth-order Runge-Kutta) and error tolerance (rtol and atol) set to 10⁻⁹.
3. Simultaneously integrate the ground-truth dynamics (obtained from the test data or its finite-difference derivatives) over the same time span.
4. At each evaluation time step, compute the HNN-conserved quantity: E_HNN(t) = H_θ(q(t), p(t)).
5. Compute the ground-truth total energy at each time step. For a real pendulum with friction, the "ground truth" energy is taken from the data itself (the actual measured q, p values plugged into the pendulum energy formula, or simply the trajectory's energy as implied by the data).
6. The energy metric is the Mean Squared Error (MSE) between the HNN-predicted energy trajectory and the ground-truth energy trajectory over the integration time span.
7. Report this MSE multiplied by 10³.

### Integration time span
The integration is performed starting from the random test point over the time span covered by the test portion of the trajectory (last 1/5 of the total trajectory duration). The exact duration depends on the sampling rate of the real pendulum data.

### Reporting
The paper reports mean ± standard deviation over multiple random seeds. The value 14 ± 5 (×10⁻³) is the mean energy MSE × 10³ for the HNN on Task 3.

## Build order

1. **Obtain the real pendulum dataset.** Download or reconstruct the single-trajectory real pendulum data from Schmidt & Lipson (2009). This provides arrays of (q, p) observations at uniform time steps. Without this data, no subsequent step can proceed.

2. **Compute finite-difference time derivatives.** From the (q, p) trajectory, compute dq/dt and dp/dt at each interior point using central finite differences (or forward/backward at endpoints). This produces the training targets. Depends on step 1.

3. **Perform the temporal train/test split.** Use the first 80% of the trajectory (by time index) as training data and the last 20% as test data. Depends on steps 1–2.

4. **Build the HNN model.** Construct a fully-connected network: Linear(2→200) → Tanh → Linear(200→200) → Tanh → Linear(200→200) → Tanh → Linear(200→1). The output is the scalar H_θ(q,p). Depends on nothing from prior steps architecturally, but will be trained on step 3 data.

5. **Implement the HNN loss function.** For a batch of (q, p, dq/dt, dp/dt), compute ∂H_θ/∂q and ∂H_θ/∂p via autograd, then compute L = mean[(∂H/∂p − dq/dt)² + (∂H/∂q + dp/dt)²]. Add L2 weight decay with coefficient 10⁻⁴. Depends on step 4.

6. **Train the HNN.** Use Adam optimizer with lr=10⁻³, full-batch training, for exactly 2000 gradient steps. Depends on steps 3, 4, 5.

7. **Implement the energy metric evaluation.** Pick a random test point from the test set. Define the ODE system using the trained HNN's symplectic gradient. Integrate using `scipy.integrate.solve_ivp` with RK45 method and rtol=atol=10⁻⁹ over the test-set time span. At each output time step, evaluate H_θ(q(t), p(t)) to get the predicted energy trajectory. Compare against the ground-truth energy (computed from the actual test data points) via MSE. Depends on steps 3, 6.

8. **Repeat over multiple random seeds and compute the mean.** Run steps 4–7 for multiple random initializations (the paper reports mean ± std, suggesting ~5–10 seeds). Average the energy MSE values across seeds. Multiply the mean by 10³. Depends on step 7.

9. **Write out `candidate_result`.** The final scalar to output is: the mean (across random seeds) of the MSE between the HNN-predicted energy H_θ(q(t), p(t)) along the integrated trajectory and the ground-truth energy along the test portion of the real pendulum trajectory, multiplied by 10³. Specifically, this is 10³ × (1/T) Σ_t [H_θ(q̂(t), p̂(t)) − E_true(t)]² where the sum is over the integration evaluation points in the test time window, averaged over random seeds. This is the value reported in the "Energy" column for "HNN" in the "Task 3: Real pendulum" row of Table 1.

## Assumptions

- **Dataset source and format:** The real pendulum data is assumed to come from the Schmidt & Lipson (2009) supplementary materials or the HNN code repository. The exact number of data points and sampling interval are not stated in the paper; we assume the dataset as distributed with the official code.

- **Finite difference scheme:** The paper says "finite difference approximations" without specifying the order or stencil. We assume central differences for interior points.

- **Ground-truth energy for the real pendulum:** The paper does not explicitly state how "true total energy" is computed for the real pendulum (which has friction and no known exact Hamiltonian). We assume it is computed from the measured (q, p) data using the standard pendulum energy formula H = mgl(1−cos q) + l²p²/(2m) with appropriate physical constants, or simply that the "ground truth energy" at each test time step is the energy computed from the actual observed (q, p) values.

- **Integration time span for energy metric:** The paper says "integrated our models according to Equation 1 starting from a random test point" but does not specify the exact duration. We assume integration over the time span of the test set (last 1/5 of the trajectory).

- **Number of random seeds:** The paper reports mean ± std but does not state how many seeds. We assume approximately 5–10 seeds based on the magnitude of the error bars.

- **Random test point selection:** The paper says "a random test point" — we assume one point is selected per seed/run for the energy metric evaluation.

- **Weight decay:** The paper states weight decay of 10⁻⁴ was used on the first three tasks (Appendix A).

- **"Three layers" interpretation:** The paper says "three layers, 200 hidden units." We interpret this as three hidden layers of 200 units each (plus input and output layers), consistent with the architecture description and common usage in the codebase.