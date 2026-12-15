## Equations / algorithm

### System definition (Task 2: Ideal Pendulum)

The Hamiltonian is:

$$H(q,p) = 2mgl(1 - \cos q) + \frac{l^2 p^2}{2m}$$

with parameters **m = 1, l = 1, g = 3**.

Hamilton's equations give the dynamics:

$$\frac{dq}{dt} = \frac{\partial H}{\partial p} = \frac{l^2 p}{m} = p$$

$$\frac{dp}{dt} = -\frac{\partial H}{\partial q} = -2mgl\sin q = -6\sin q$$

### Data generation

1. Sample initial coordinates (q₀, p₀) such that the total energy H(q₀, p₀) is uniformly distributed in **[1.3, 2.3]**.
2. Generate **25 training trajectories** and **25 test trajectories**, each with **30 observations**.
3. Integrate each trajectory using `scipy.integrate.solve_ivp` with the **RK45** (fourth-order Runge-Kutta) method and error tolerance **1e-9**.
4. At each observation, record the state (q, p) and the analytic time derivatives (dq/dt, dp/dt) as targets.
5. Add **Gaussian noise with standard deviation σ = 0.1** to every data point (q, p, dq/dt, dp/dt).

### HNN model architecture

- Input: 2-dimensional vector (q, p)
- Three fully-connected hidden layers, each with **200 units** and **tanh** activations
- Output: single scalar H_θ(q, p)
- Weight decay: **1e-4** (L2 regularization on all weights)

### HNN loss (Equation 3)

$$L_{HNN} = \left\|\frac{\partial H_\theta}{\partial p} - \frac{dq}{dt}\right\|^2 + \left\|\frac{\partial H_\theta}{\partial q} + \frac{dp}{dt}\right\|^2$$

The partial derivatives ∂H_θ/∂p and ∂H_θ/∂q are computed via automatic differentiation (in-graph gradients). The loss is the **mean** over all data points in the batch (full-batch since batch size = total number of examples = 25 × 30 = 750).

### Training procedure

- Optimizer: **Adam** with learning rate **1e-3**
- Batch size: **750** (full batch — all training examples)
- Number of gradient steps: **2000**
- Weight decay: **1e-4**

Since the paper uses Adam (a first-order optimizer) as its sole optimizer for Tasks 1–3, no L-BFGS warm-start schedule is needed. Train for exactly 2000 Adam steps.

### Test loss evaluation

After training, compute the HNN loss (Equation 3 above) on the **25 test trajectories × 30 observations = 750 test points**, using the same mean-squared-error formulation. This is the **L2 test loss**.

The reported value in Table 1 is this test loss **multiplied by 10³**.

### Multiple runs

Table 1 reports mean ± standard deviation, implying multiple independent training runs (different random seeds for initialization and noise). Run the experiment over multiple seeds (e.g., 5–10) and report the mean test loss × 10³.

## Build order

1. **Implement the pendulum ODE and data generator.** Write a function that, given m=1, l=1, g=3, samples initial conditions with energy uniformly in [1.3, 2.3], integrates using `scipy.integrate.solve_ivp` (method='RK45', rtol=1e-9, atol=1e-9) to produce 30 evenly-spaced observations per trajectory, computes analytic derivatives (dq/dt = p, dp/dt = -6 sin q), and adds Gaussian noise σ=0.1. Generate 25 train + 25 test trajectories. *Depends on nothing.*

2. **Implement the HNN model.** Build a fully-connected network: input dim 2 → 200 tanh → 200 tanh → 200 tanh → output dim 1. The forward pass computes H_θ(q,p). Use `torch.autograd.grad` (or equivalent) to compute ∂H_θ/∂q and ∂H_θ/∂p. *Depends on step 1 for knowing input/output dimensions.*

3. **Implement the HNN loss function.** Given a batch of (q, p, dq/dt, dp/dt), compute the loss as mean over all points of [(∂H_θ/∂p − dq/dt)² + (∂H_θ/∂q + dp/dt)²]. Add L2 weight decay term with coefficient 1e-4. *Depends on step 2 for the model and its gradients.*

4. **Implement the training loop.** Use Adam optimizer with lr=1e-3, full batch (750 training points), for exactly 2000 gradient steps. *Depends on steps 1–3.*

5. **Evaluate test loss.** After training, compute the HNN loss (without weight decay) on the 750 test points. Multiply the resulting scalar by 10³. Repeat over multiple random seeds and average. *Depends on step 4 for the trained model and step 1 for the test data.*

6. **Write out `candidate_result`.** The single scalar to output is: **the mean (over seeds) of the HNN L2 test loss on Task 2 (Ideal pendulum), multiplied by 10³**. Specifically, this is 1000 × (1/750) × Σᵢ [(∂H_θ/∂pᵢ − dqᵢ/dt)² + (∂H_θ/∂qᵢ + dpᵢ/dt)²] evaluated on the 750 noisy test observations, averaged over independent training runs. This is the value that appears in the "HNN / Test loss" column for Task 2 in Table 1.

## Assumptions

- **Noise interpretation**: The paper writes "Gaussian noise with standard deviation σ² = 0.1." This is interpreted as σ = 0.1 (standard deviation), not σ² = 0.1 (variance), based on the notation "standard deviation σ²" being a typographical convention where σ² labels the noise level parameter.
- **Noise applied to derivatives**: The paper says noise is added to "every data point." Since each observation is a concatenation of (q, p) and the targets are analytic derivatives, noise σ=0.1 is added to q, p, dq/dt, and dp/dt independently.
- **Energy sampling procedure**: Initial conditions are sampled such that H(q₀,p₀) is uniform in [1.3, 2.3]. The specific method (e.g., sample q uniformly then solve for p, or sample in polar-like coordinates) is not stated; we assume sampling q uniformly in a valid range and solving for p to achieve the target energy.
- **Trajectory time span**: The paper does not state the total integration time or time spacing for the 30 observations per trajectory. We assume a reasonable time span (e.g., t ∈ [0, 10] or similar) with 30 evenly-spaced points.
- **Number of seeds for mean/std**: Table 1 reports mean ± std but does not state how many runs. We assume at least 5 independent runs.
- **Loss is mean (not sum)**: The L2 loss is computed as the mean squared error over all 750 test points, consistent with standard PyTorch `MSELoss(reduction='mean')` behavior.
- **Weight decay not included in reported test loss**: The test loss metric is the pure HNN loss without the weight decay regularization term.
- **Optimizer is Adam only**: The paper explicitly states Adam with lr=1e-3 for 2000 steps for Tasks 1–3. No L-BFGS or second-order optimizer is used.