## Equations / algorithm

### System definition (Task 2: Ideal Pendulum)

The Hamiltonian of the ideal pendulum is:

$$H = 2mgl(1 - \cos q) + \frac{l^2 p^2}{2m}$$

with parameters **m = 1, l = 1, g = 3**.

The equations of motion derived from Hamilton's equations (Eq. 2 in the paper) are:

$$\frac{dq}{dt} = \frac{\partial H}{\partial p} = \frac{l^2 p}{m} = p$$

$$\frac{dp}{dt} = -\frac{\partial H}{\partial q} = -2mgl\sin q = -6\sin q$$

### Data generation

1. Sample initial coordinates (q₀, p₀) such that the total energy H(q₀, p₀) is uniformly distributed in the range **[1.3, 2.3]**.
2. Generate **25 training trajectories** and **25 test trajectories**.
3. Each trajectory contains **30 observations**.
4. Each observation is a concatenation of (q, p) and the analytic time derivatives (dq/dt, dp/dt).
5. Add **Gaussian noise with standard deviation σ = 0.1** to every data point.
6. Integrate trajectories using **scipy.integrate.solve_ivp** with the **fourth-order Runge-Kutta** method and error tolerance **1e-9**.

### Baseline model architecture

- Fully-connected neural network.
- Input: vector (q, p) of dimension 2.
- Output: vector (dq/dt, dp/dt) of dimension 2 (predicted directly, no Hamiltonian structure).
- **3 layers** (i.e., 2 hidden layers + 1 output layer), **200 hidden units per hidden layer**, **tanh activations**.
- Weight decay: **1e-4**.

### Training procedure

- Optimizer: **Adam** with learning rate **1e-3**.
- Batch size: **total number of training examples** (full-batch; 25 trajectories × 30 observations = 750 samples).
- Number of gradient steps: **2000**.
- Loss: **L2 (mean squared error)** between predicted (dq/dt, dp/dt) and the analytic targets.

$$L_{\text{baseline}} = \left\| \hat{\dot{q}} - \dot{q} \right\|^2 + \left\| \hat{\dot{p}} - \dot{p} \right\|^2$$

averaged over all training samples.

### Metric extraction

After training for 2000 steps, compute the **L2 training loss** on the full training set. Multiply this value by **10³** to obtain the reported number.

## Build order

1. **Implement the pendulum ODE and trajectory generator.** Write a function that, given initial (q₀, p₀), integrates dq/dt = p, dp/dt = −6 sin(q) using `scipy.integrate.solve_ivp` with method `'RK45'` (or explicit RK4) and `rtol=1e-9, atol=1e-9`. Each trajectory must produce 30 evenly-spaced observations. The time span per trajectory must be chosen so that 30 observations are produced. *Depends on nothing.*

2. **Implement energy-based initial-condition sampling.** Write a sampler that draws (q₀, p₀) pairs such that H(q₀, p₀) = 2·1·3·(1−cos q₀) + p₀²/2 is uniformly distributed in [1.3, 2.3]. Use rejection sampling or parameterize by energy level. Generate 25 training and 25 test trajectories. *Depends on step 1 for the Hamiltonian evaluation.*

3. **Add Gaussian noise.** To every component of every observation (q, p, dq/dt, dp/dt), add independent Gaussian noise with σ = 0.1. The analytic derivatives dq/dt = p and dp/dt = −6 sin(q) are computed from the *noiseless* trajectory values before noise is added to the observation vectors. *Depends on steps 1–2.*

4. **Build the baseline neural network.** Construct a fully-connected network: input dim 2 → hidden 200 (tanh) → hidden 200 (tanh) → output dim 2. Use PyTorch or equivalent. Initialize with the framework's default initialization (e.g., Kaiming/Xavier uniform). *Depends on nothing architectural, but will consume data from step 3.*

5. **Train the baseline model.** Use Adam optimizer with lr = 1e-3 and weight decay = 1e-4. Full-batch training over all 750 training samples. Train for exactly **2000 gradient steps**. The loss at each step is the mean over all 750 samples of [(q̇_pred − q̇_true)² + (ṗ_pred − ṗ_true)²]. *Depends on steps 3 and 4.*

6. **Compute and report the final training loss.** After the 2000th gradient step, evaluate the L2 loss on the full training set (all 750 samples). Multiply this scalar by 10³. Write the result as `candidate_result`. Specifically: `candidate_result = 1000 * mean_over_all_training_samples( (q̇_pred − q̇_true)² + (ṗ_pred − ṗ_true)² )`. This is the baseline train loss × 10³ for Task 2 (Ideal pendulum) as reported in Table 1.

## Assumptions

- **Time span per trajectory:** The paper does not state the integration time span for each of the 30-observation trajectories. We assume a total time span of **t ∈ [0, 10]** with 30 evenly spaced time points (Δt ≈ 0.345 s), which is a common choice for pendulum dynamics at g = 3 and provides several oscillation periods.

- **Noise application to derivatives:** The paper states noise is added to "every data point." We assume noise is added independently to all four components (q, p, dq/dt, dp/dt) of each observation, with σ = 0.1 for each.

- **Loss definition (mean vs. sum):** The paper says "L2 train loss." We assume this is the **mean** squared error over all training samples (standard in PyTorch's `nn.MSELoss` with default reduction='mean'), not the sum.

- **Number of hidden layers:** The paper states "three layers, 200 hidden units." We interpret this as 2 hidden layers of 200 units each plus 1 output layer (3 weight layers total), which is the standard interpretation in the HNN codebase.

- **Weight decay:** The paper states weight decay of 1e-4 was used on the first three tasks (Appendix A). We include this in the Adam optimizer.

- **Random seed / initialization:** The paper reports results as mean ± std over multiple runs. We assume a single run with default framework initialization is sufficient to land within the reported tolerance.

- **Optimizer is Adam only (no L-BFGS):** The paper explicitly states Adam with lr=1e-3 for 2000 steps for Tasks 1–3. No second-order optimizer or warm-start schedule is needed.