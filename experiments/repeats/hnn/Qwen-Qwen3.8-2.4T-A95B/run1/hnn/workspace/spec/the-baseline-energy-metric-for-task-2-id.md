## Equations / algorithm

### System definition (Task 2: Ideal Pendulum)

The Hamiltonian is:

$$H(q,p) = 2mgl(1 - \cos q) + \frac{l^2 p^2}{2m}$$

with parameters **m = 1, l = 1, g = 3**.

Hamilton's equations of motion:

$$\dot{q} = \frac{\partial H}{\partial p} = \frac{l^2 p}{m} = p$$

$$\dot{p} = -\frac{\partial H}{\partial q} = -2mgl\sin q = -6\sin q$$

### Data generation

1. Sample initial coordinates (q₀, p₀) such that the total energy H(q₀, p₀) is uniformly distributed in **[1.3, 2.3]**.
2. Generate **25 training trajectories** and **25 test trajectories**, each with **30 observations**.
3. Integrate Hamilton's equations using **scipy.integrate.solve_ivp** with the **RK45** (fourth-order Runge-Kutta) method and error tolerance **rtol = atol = 1e-9**.
4. Add **Gaussian noise with standard deviation σ = 0.1** to every data point (both q and p components).
5. Compute analytic time derivatives (dq/dt, dp/dt) as targets from Hamilton's equations.

### Baseline neural network architecture

- **Input**: concatenated vector (q, p), dimension 2.
- **Output**: predicted vector (dq/dt, dp/dt), dimension 2.
- **Architecture**: 3 fully-connected layers, **200 hidden units** per hidden layer, **tanh** activations.
- The network directly maps (q, p) → (dq/dt, dp/dt) without any Hamiltonian structure.

### Training

- **Optimizer**: Adam with learning rate **1e-3**.
- **Batch size**: full batch (all training examples per step).
- **Number of gradient steps**: **2000**.
- **Weight decay**: **1e-4** (L2 regularization on weights).
- **Loss**: L2 (mean squared error) between predicted and analytic time derivatives:

$$L_{\text{baseline}} = \left\|\hat{\dot{q}} - \dot{q}\right\|^2 + \left\|\hat{\dot{p}} - \dot{p}\right\|^2$$

### Energy metric evaluation

1. Select a **random test point** (q₀, p₀) from the test set.
2. Integrate the **baseline model's** predicted dynamics from that initial condition using **scipy.integrate.solve_ivp** with **RK45** and error tolerance **1e-9**. The integration time span should cover the same duration as the original test trajectories (30 observations).
3. Simultaneously integrate the **ground-truth** Hamilton's equations from the same initial condition over the same time span.
4. At each time step, compute the **true total energy**:

$$E_{\text{true}}(t) = 2 \cdot 1 \cdot 3 \cdot 1 \cdot (1 - \cos q(t)) + \frac{1^2 \cdot p(t)^2}{2 \cdot 1} = 6(1-\cos q) + \frac{p^2}{2}$$

   using the ground-truth trajectory coordinates.
5. Compute the **predicted total energy** using the same formula but with the baseline model's predicted (q, p) coordinates.
6. The **energy metric** is the **Mean Squared Error (MSE)** between the true total energy and the predicted total energy across all integration time steps.
7. Report this MSE **multiplied by 10³**.

### Multiple seeds

The paper reports results as mean ± standard deviation over multiple random seeds. To reproduce the central value, run the full pipeline (data generation, training, evaluation) over multiple random seeds and average the energy metric.

## Build order

1. **Implement the pendulum Hamiltonian and its derivatives.** Write functions for H(q,p) = 6(1−cos q) + p²/2, dq/dt = p, dp/dt = −6 sin q. Everything downstream depends on these being correct; an error here propagates to data generation, training targets, and the energy metric.

2. **Implement trajectory generation.** Using scipy.integrate.solve_ivp with method='RK45', rtol=1e-9, atol=1e-9, integrate Hamilton's equations to produce 25 training and 25 test trajectories of 30 observations each. Initial conditions must be sampled so that H(q₀,p₀) is uniform in [1.3, 2.3]. This step depends on step 1 for the ODE right-hand side and the energy function used to filter/sample initial conditions.

3. **Add noise and compute targets.** Add Gaussian noise with σ=0.1 to all (q, p) data points. Compute analytic time-derivative targets (dq/dt, dp/dt) from the *noisy* coordinates using the formulas from step 1. This depends on step 2 for the raw trajectories.

4. **Build the baseline neural network.** Construct a fully-connected network: input dim 2 → hidden 200 (tanh) → hidden 200 (tanh) → output dim 2. This is the "3 layers, 200 hidden units" architecture. Skipping this means there is no model to train.

5. **Train the baseline model.** Use Adam optimizer with lr=1e-3, full-batch training, weight decay 1e-4, for exactly 2000 gradient steps. The loss is MSE between the network's output (predicted dq/dt, dp/dt) and the analytic targets from step 3. This depends on steps 3 and 4.

6. **Integrate the trained baseline model's dynamics.** Starting from a randomly chosen test-set initial condition, integrate the baseline model's predicted vector field (dq/dt, dp/dt) = NN(q, p) using scipy.integrate.solve_ivp with RK45 and tolerance 1e-9 over the same time span as the test trajectories. Also integrate the ground-truth dynamics from the same initial condition. This depends on step 5 for the trained model and step 2 for the test initial conditions and time span.

7. **Compute the energy MSE metric.** At each integration time point, evaluate E = 6(1−cos q) + p²/2 for both the ground-truth and baseline-predicted trajectories. Compute MSE between these two energy time series. This depends on step 6.

8. **Average over multiple random seeds and scale.** Repeat steps 2–7 over multiple random seeds (the paper reports mean ± std). Average the energy MSE values across seeds. Multiply the mean by 10³. Write out this single scalar as `candidate_result`: **the mean (over random seeds) of the MSE between the ground-truth total energy E(t) = 6(1−cos q_true(t)) + p_true(t)²/2 and the baseline-model-predicted total energy E(t) = 6(1−cos q_pred(t)) + p_pred(t)²/2, evaluated along trajectories integrated from a random test initial condition, multiplied by 10³.**

## Assumptions

- **Number of random seeds**: The paper reports mean ± std but does not state how many seeds were used. We assume **10 seeds**, which is a common default and consistent with the ±10 uncertainty reported.
- **Integration time span for energy evaluation**: The paper says "integrated our models according to Equation 1 starting from a random test point" but does not specify the exact time span. We assume the integration covers the same time duration as one test trajectory (30 observations at whatever time spacing was used for data generation).
- **Time spacing of observations**: The paper states 30 observations per trajectory but does not explicitly state the time step Δt or total integration time. We assume a total integration time of **t ∈ [0, ~10]** with uniform spacing (Δt ≈ 10/29), consistent with the pendulum dynamics at g=3 and the energy range [1.3, 2.3] which corresponds to large-amplitude (near-separatrix) oscillations with periods on the order of a few time units.
- **Noise application to derivatives**: The paper says noise is added to every data point. We assume the analytic time derivatives are computed from the *noisy* (q, p) values (i.e., dq/dt = p_noisy, dp/dt = −6 sin(q_noisy)), since the model must learn from the noisy observations.
- **Sampling initial conditions uniformly in energy**: The paper says "sampled initial coordinates with total energies uniformly distributed between [1.3, 2.3]." We assume this means: sample E uniformly in [1.3, 2.3], then sample a point on the constant-energy contour H(q,p) = E uniformly (e.g., by sampling q and solving for p, or by rejection sampling in (q,p) space).
- **Weight decay**: The supplementary material states weight decay of 1e-4 was used on the first three tasks. We apply L2 regularization with coefficient 1e-4 to all network weights.
- **"Random test point" for energy evaluation**: We assume one test trajectory is selected at random and its first observation is used as the initial condition for the energy-metric integration. Alternatively, a single random (q,p) from the test set is used. The MSE is computed over the resulting integrated trajectory.
- **Training schedule**: The paper states Adam optimizer with 2000 gradient steps. No L-BFGS or second-order optimizer is mentioned for Tasks 1–3, so no warm-start schedule is needed. Training is straightforward Adam for 2000 steps.