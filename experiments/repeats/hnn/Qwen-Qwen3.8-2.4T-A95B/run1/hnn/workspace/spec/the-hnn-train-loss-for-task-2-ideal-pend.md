## Equations / algorithm

### System definition (Task 2: Ideal Pendulum)

The Hamiltonian of the ideal pendulum is:

$$H(q,p) = 2mgl(1 - \cos q) + \frac{l^2 p^2}{2m}$$

with parameters **m = 1, l = 1, g = 3**.

Hamilton's equations of motion:

$$\frac{dq}{dt} = \frac{\partial H}{\partial p} = \frac{l^2 p}{m} = p$$

$$\frac{dp}{dt} = -\frac{\partial H}{\partial q} = -2mgl\sin q = -6\sin q$$

### Data generation

1. Sample initial coordinates (q₀, p₀) such that the total energy H(q₀, p₀) is uniformly distributed in the range **[1.3, 2.3]**.
2. Generate **25 training trajectories** and **25 test trajectories**.
3. Each trajectory contains **30 observations** (time steps).
4. Integrate the true dynamics using **scipy.integrate.solve_ivp** with the **RK45** (fourth-order Runge-Kutta) method and error tolerance **1e-9**.
5. Each observation is a concatenation **(q, p)**.
6. Add **Gaussian noise with standard deviation σ = 0.1** to every data point (both q and p components).
7. Compute analytic time derivatives as targets: dq/dt = p, dp/dt = −6 sin(q) (evaluated at the noisy or clean coordinates — see Assumptions).

### HNN model architecture

- **Input**: 2-dimensional vector (q, p)
- **Output**: 1-dimensional scalar H_θ(q, p)
- **Architecture**: 3 fully-connected layers, **200 hidden units** per hidden layer, **tanh** activations on hidden layers, linear output.
- Concretely: Linear(2→200) → tanh → Linear(200→200) → tanh → Linear(200→1)

### HNN loss function

$$L_{HNN} = \left\|\frac{\partial H_\theta}{\partial p} - \frac{\partial q}{\partial t}\right\|^2 + \left\|\frac{\partial H_\theta}{\partial q} + \frac{\partial p}{\partial t}\right\|^2$$

The partial derivatives ∂H_θ/∂p and ∂H_θ/∂q are computed via automatic differentiation (in-graph gradients). The loss is an **L2 (mean squared error)** loss computed over the full training set (batch size = total number of training examples = 25 × 30 = 750).

### Training procedure

- **Optimizer**: Adam with learning rate **1e-3**
- **Batch size**: full batch (all 750 training examples)
- **Number of gradient steps**: **2000**
- **Weight decay**: **1e-4** (L2 regularization on network weights)
- **Training schedule**: Since the paper uses Adam (a first-order optimizer) as its sole optimizer for Tasks 1–3, no L-BFGS warm-start is needed. Train for exactly 2000 Adam steps with full-batch gradient descent.

### Reported metric

After training, compute the **L2 train loss** (the HNN loss from Equation 3 evaluated on the full training set, without noise augmentation or dropout — a deterministic forward pass). The value reported in Table 1 is this loss **multiplied by 10³**.

The paper reports: HNN Train loss × 10³ = 33 ± 2 for Task 2.

## Build order

1. **Implement the pendulum ODE and data generator.** Write a function that, given initial conditions (q₀, p₀), integrates dq/dt = p, dp/dt = −6 sin(q) using `scipy.integrate.solve_ivp` with method='RK45' and rtol=atol=1e-9 to produce 30 evenly-spaced observations. Implement the energy-based initial-condition sampler: repeatedly sample (q₀, p₀) from a bounding box until H(q₀,p₀) = 6(1−cos q₀) + p₀²/2 falls in [1.3, 2.3], or parameterize the sampling directly on the energy shell. Generate 25 training and 25 test trajectories. Add i.i.d. Gaussian noise with σ=0.1 to every coordinate. Compute analytic derivative targets. *Depends on nothing.*

2. **Build the HNN model.** Implement a 3-layer fully-connected network (2→200→200→1) with tanh hidden activations and a linear output. The forward pass takes (q, p) and returns scalar H_θ. Enable gradient tracking on the input so that ∂H_θ/∂q and ∂H_θ/∂p can be computed via autograd. *Depends on step 1 for the input/output format.*

3. **Implement the HNN loss.** Given a batch of (q, p, dq/dt, dp/dt), compute ∂H_θ/∂p and ∂H_θ/∂q via autograd, then compute the MSE: mean over all samples of [(∂H_θ/∂p − dq/dt)² + (∂H_θ/∂q + dp/dt)²]. Add L2 weight-decay term with coefficient 1e-4. *Depends on step 2 for the model and step 1 for the data tensors.*

4. **Train the HNN.** Use the Adam optimizer with lr=1e-3, full batch (750 samples), for exactly 2000 gradient steps. Log the training loss at each step. *Depends on steps 1–3.*

5. **Evaluate and extract the final scalar.** After the 2000th training step, perform one final forward pass over the entire training set (no gradient computation needed for the loss value itself, but autograd is needed for the HNN partial derivatives). Compute the HNN L2 train loss as defined in step 3 (excluding the weight-decay term from the reported metric — the reported loss is the data-fit MSE only). Multiply this scalar by 10³. Write the result as `candidate_result`. Specifically: `candidate_result` = 1000 × (1/N) Σᵢ [(∂H_θ/∂p|ᵢ − dq/dt|ᵢ)² + (∂H_θ/∂q|ᵢ + dp/dt|ᵢ)²], where N = 750 is the number of training observations, evaluated after 2000 Adam steps. *Depends on step 4 for the trained weights.*

## Assumptions

- **Time spacing of the 30 observations per trajectory**: The paper does not state the total integration time or the spacing between the 30 observations. We assume observations are evenly spaced over a time interval chosen so that the pendulum completes roughly one full oscillation period. For energy range [1.3, 2.3] with g=3, the period is approximately 2–3 seconds, so we assume a total integration time of about 2 seconds with dt ≈ 2/29 ≈ 0.069 s between observations. Alternatively, a total time of 1 second with dt ≈ 1/29 may be used. The exact choice affects the magnitude of the time derivatives and hence the loss scale.

- **Noise interpretation (σ² = 0.1)**: The paper writes "Gaussian noise with standard deviation σ² = 0.1." This is ambiguous: σ² = 0.1 could mean variance = 0.1 (so σ ≈ 0.316) or it could be a notational slip meaning σ = 0.1. We assume **σ = 0.1** (standard deviation), consistent with the notation being read as "σ = 0.1" where the superscript 2 is a typo or refers to the second noise parameter in a list.

- **Derivative targets computed at noisy vs. clean coordinates**: The paper says "we used analytic time derivatives as the targets." It is unclear whether dq/dt and dp/dt are evaluated at the noisy (q,p) or the clean (q,p). We assume they are evaluated at the **clean** (pre-noise) coordinates, since the analytic derivatives are properties of the true trajectory.

- **Weight decay included or excluded from reported loss**: The paper mentions weight decay of 1e-4 for Tasks 1–3. The reported "L2 train loss" in Table 1 is assumed to be the **data-fit loss only** (Equation 3), not including the weight-decay regularization term.

- **Loss is mean (not sum) over samples**: The L2 loss is assumed to be the **mean** squared error over all 750 training observations, consistent with standard PyTorch `nn.MSELoss(reduction='mean')` convention.

- **Random seed and initialization**: The paper does not specify a random seed or weight initialization scheme. We assume standard PyTorch default initialization (Kaiming uniform for linear layers) and note that the ±2 uncertainty in the reported value (33 ± 2) accounts for run-to-run variability.

- **Number of hidden layers**: "Three layers" is interpreted as **two hidden layers** of 200 units each plus one output layer (i.e., 3 weight matrices total: 2→200, 200→200, 200→1), which is the standard reading in the neural-network literature when the input layer is not counted.

- **Energy sampling procedure**: "Sampled initial coordinates with total energies uniformly distributed between [1.3, 2.3]" is implemented by sampling E uniformly in [1.3, 2.3], then sampling a point on the constant-energy contour H(q,p) = E uniformly (e.g., by sampling q uniformly in the allowed range for that energy and solving for p, with random sign).