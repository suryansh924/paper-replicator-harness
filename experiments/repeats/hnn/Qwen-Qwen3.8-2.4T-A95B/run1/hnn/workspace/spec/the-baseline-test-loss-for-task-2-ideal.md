## Equations / algorithm

### Task 2: Ideal Pendulum — Baseline NN Test Loss

**System Hamiltonian (ground truth):**

$$H = 2mgl(1-\cos q) + \frac{l^2 p^2}{2m}$$

with parameters $m = 1$, $l = 1$, $g = 3$.

**True dynamics (symplectic gradient of H):**

$$\frac{dq}{dt} = \frac{\partial H}{\partial p} = p, \qquad \frac{dp}{dt} = -\frac{\partial H}{\partial q} = -g\sin q = -3\sin q$$

**Dataset generation:**
1. Sample initial coordinates $(q_0, p_0)$ such that the total energy $H(q_0,p_0)$ is uniformly distributed in $[1.3, 2.3]$.
2. Integrate the true ODE system using 4th-order Runge-Kutta (`scipy.integrate.solve_ivp`, method `'RK45'` or `'RK4'`, with `rtol=1e-9`, `atol=1e-9`) to produce trajectories of 30 observations each.
3. Construct 25 training trajectories and 25 test trajectories.
4. Add i.i.d. Gaussian noise with standard deviation $\sigma = 0.1$ to every data point (both $q$ and $p$ components).
5. Each observation is the concatenation $(q, p)$; the target derivative is the analytic $(\dot{q}, \dot{p}) = (p,\, -3\sin q)$ evaluated at the *noisy* coordinates.

**Baseline NN architecture:**
- Input: 2-dimensional vector $(q, p)$.
- Three fully-connected hidden layers, each with 200 units and `tanh` activation.
- Output: 2-dimensional vector $(\hat{\dot{q}}, \hat{\dot{p}})$ predicted directly.
- Weight decay (L2 regularization on weights): $10^{-4}$.

**Training:**
- Optimizer: Adam with learning rate $10^{-3}$.
- Batch size: full batch (all training examples per step).
- Number of gradient steps: 2000.
- Loss: L2 (mean squared error) between predicted derivatives and analytic target derivatives, plus weight-decay term.

**Test loss computation:**
- After training, evaluate the same L2 loss (without weight decay) on the 25 test trajectories (750 points total).
- The reported value in Table 1 is this test loss multiplied by $10^3$.

**Training schedule (operational):**
Since the paper specifies Adam for 2000 steps as the sole optimizer for Tasks 1–3, no L-BFGS warm-start is needed. Train with Adam for exactly 2000 full-batch gradient steps at learning rate $10^{-3}$. Use default Adam hyperparameters ($\beta_1=0.9$, $\beta_2=0.999$, $\epsilon=10^{-8}$).

## Build order

1. **Implement the pendulum ODE and trajectory generator.** Write a function that, given an initial energy $E \in [1.3, 2.3]$, samples a valid $(q_0, p_0)$ on that energy contour, then integrates $\dot{q}=p$, $\dot{p}=-3\sin q$ using `scipy.integrate.solve_ivp` with RK45 and tolerances `rtol=1e-9, atol=1e-9` to produce 30 evenly-spaced observations. Depends on nothing prior.

2. **Generate the full dataset.** Call the generator from step 1 to produce 50 trajectories (25 train, 25 test). Add Gaussian noise with $\sigma=0.1$ to all $(q,p)$ values. Compute analytic derivatives $(\dot{q}, \dot{p}) = (p_{\text{noisy}}, -3\sin(q_{\text{noisy}}))$ at the noisy coordinates. Depends on step 1.

3. **Build the baseline NN model.** Construct a fully-connected network: input dim 2 → 200 tanh → 200 tanh → 200 tanh → output dim 2. Initialize with default framework initialization (e.g., PyTorch default `kaiming_uniform` or Xavier). Depends on nothing prior but must exist before step 4.

4. **Implement the training loop.** Full-batch Adam optimizer, lr=$10^{-3}$, weight decay=$10^{-4}$, for exactly 2000 steps. Loss = MSE between network output and analytic derivatives over all training points. Depends on steps 2 and 3.

5. **Compute and report the test loss.** After training completes, evaluate MSE between network predictions and analytic derivatives on the 25 test trajectories (750 points), *without* the weight-decay term. Multiply the resulting scalar by $10^3$. Depends on steps 2, 3, and 4.

6. **Final output.** Write out as `candidate_result` the scalar equal to the baseline NN's mean-squared-error test loss on Task 2 (Ideal pendulum) multiplied by $10^3$. Specifically: the average over all 750 test observations of $\|\hat{\mathbf{y}}_i - \mathbf{y}_i\|^2$ (where $\hat{\mathbf{y}}_i$ is the 2D predicted derivative and $\mathbf{y}_i$ is the 2D analytic derivative), times 1000. This is the single number that appears in the "Baseline / Test loss" column for Task 2 in Table 1.

## Assumptions

- **Noise standard deviation:** The paper writes "Gaussian noise with standard deviation σ² = 0.1." This is interpreted as σ = 0.1 (i.e., the variance is 0.01), consistent with the notation being a typographical conflation of σ and σ². The same phrasing is used for Task 1 where the context makes σ = 0.1 the only reasonable reading.

- **Time span and spacing of trajectories:** The paper does not state the integration time span or whether the 30 observations are evenly spaced in time. We assume a total integration time of $T = 10$ seconds with 30 evenly-spaced observations (Δt ≈ 0.345 s), which is a common choice in the HNN codebase and produces trajectories covering several oscillation periods for energies in [1.3, 2.3].

- **Initial coordinate sampling:** The paper states energies are "uniformly distributed between [1.3, 2.3]" but does not specify how the angle/momentum are sampled on a given energy contour. We assume $q_0$ is sampled uniformly from the allowed range for that energy and $p_0$ is determined (with random sign) from the energy constraint.

- **Loss definition (mean vs. sum):** "L2 loss" is interpreted as mean squared error (averaged over all data points and both output dimensions), consistent with standard PyTorch `nn.MSELoss` with `reduction='mean'`.

- **Weight decay inclusion in reported loss:** The reported test loss is assumed to exclude the weight-decay regularization term (pure data MSE on test set).

- **Analytic derivatives at noisy coordinates:** The target derivatives $(\dot{q}, \dot{p})$ are computed analytically from the *noisy* $(q, p)$ values rather than from the clean trajectory, since the model receives noisy inputs and must predict derivatives of those inputs.

- **Number of runs for mean/std:** Table 1 reports "35 ± 2" suggesting multiple random seeds. A single run is sufficient to produce a candidate within tolerance; the implementation should use one fixed random seed for reproducibility.

- **Framework and initialization:** PyTorch default initialization is assumed. The paper does not specify an initialization scheme.