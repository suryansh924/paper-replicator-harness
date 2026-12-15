## Equations / algorithm

### System and data generation

The ideal mass-spring system has Hamiltonian:

$$H = \frac{1}{2}kq^2 + \frac{p^2}{2m}$$

with $k = m = 1$, so $H = \frac{1}{2}q^2 + \frac{1}{2}p^2$.

Hamilton's equations give the dynamics:
$$\frac{dq}{dt} = \frac{\partial H}{\partial p} = p, \qquad \frac{dp}{dt} = -\frac{\partial H}{\partial q} = -q$$

**Data generation:**
1. Sample 25 training trajectories and 25 test trajectories. For each trajectory, sample initial coordinates $(q_0, p_0)$ such that the total energy $H_0 = \frac{1}{2}(q_0^2 + p_0^2)$ is drawn uniformly from $[0.2, 1.0]$. The angle on the energy contour is drawn uniformly from $[0, 2\pi)$.
2. Each trajectory has 30 observations. Integrate the ODE system using `scipy.integrate.solve_ivp` with the RK45 method and error tolerance $10^{-9}$. The time span and spacing for the 30 observations per trajectory is not explicitly stated; assume 30 equally-spaced time points over $t \in [0, 2\pi]$ (one full period of the oscillator).
3. Add i.i.d. Gaussian noise with standard deviation $\sigma = 0.1$ to every coordinate of every observation (both $q$ and $p$ components).
4. Each observation is a concatenation $(q, p)$, so the input dimension is 2.
5. Compute analytic time derivatives as targets: $\dot{q} = p$, $\dot{p} = -q$ (using the *noisy* observed values of $q$ and $p$).

### HNN architecture

- Fully-connected neural network: input dim 2 → 200 hidden units (tanh) → 200 hidden units (tanh) → 200 hidden units (tanh) → output dim 1 (scalar $H_\theta$).
- Three hidden layers, 200 units each, tanh activations throughout.
- Weight decay: $10^{-4}$ (L2 regularization on all weights).

### HNN loss (Equation 3)

$$\mathcal{L}_{\text{HNN}} = \left\|\frac{\partial H_\theta}{\partial p} - \frac{dq}{dt}\right\|^2 + \left\|\frac{\partial H_\theta}{\partial q} + \frac{dp}{dt}\right\|^2$$

where the partial derivatives $\partial H_\theta / \partial q$ and $\partial H_\theta / \partial p$ are computed via automatic differentiation (in-graph gradient of the scalar output with respect to the 2-d input). The targets $dq/dt$ and $dp/dt$ are the analytic derivatives. The $\|\cdot\|^2$ denotes the mean squared error over all samples in the batch (i.e., mean over the 25×30 = 750 training points of the sum of the two squared residual terms).

### Training procedure

- **Optimizer:** Adam with learning rate $10^{-3}$.
- **Batch size:** Full batch (all 750 training examples per step).
- **Number of gradient steps:** 2000.
- **Weight decay:** $10^{-4}$ applied as L2 penalty on all network weights.

Since the paper uses Adam (a first-order optimizer) as its sole optimizer for Tasks 1–3, no L-BFGS warm-start schedule is needed. Train for exactly 2000 Adam steps at lr=1e-3 with full-batch gradients.

### Metric extraction

After 2000 training steps, compute the **L2 train loss** on the full training set (all 750 points) using the HNN loss formula above. This is the value $\mathcal{L}_{\text{HNN}}$ evaluated on the training data at the end of training. The reported number in Table 1 is this loss multiplied by $10^3$.

## Build order

1. **Implement the ODE integrator and data generator.** Using `scipy.integrate.solve_ivp` (RK45, rtol=atol=1e-9), generate 50 trajectories (25 train, 25 test) of the ideal mass-spring system with $k=m=1$. Each trajectory: sample initial energy uniformly in [0.2, 1.0], sample initial angle uniformly in [0, 2π), integrate for 30 equally-spaced time points over [0, 2π]. Add Gaussian noise σ=0.1 to all coordinates. Compute analytic derivatives $\dot{q}=p$, $\dot{p}=-q$ from the noisy observations. *Depends on nothing prior.*

2. **Build the HNN model.** Construct a fully-connected network: Linear(2→200) → Tanh → Linear(200→200) → Tanh → Linear(200→200) → Tanh → Linear(200→1). The forward pass takes a batch of (q, p) pairs, requires grad on the input, computes the scalar output $H_\theta$, then uses `torch.autograd.grad` to obtain $\partial H_\theta/\partial q$ and $\partial H_\theta/\partial p$. *Depends on step 1 for knowing input/output dimensions.*

3. **Implement the HNN loss function.** Given a batch of inputs $(q, p)$ and targets $(\dot{q}, \dot{p})$, compute:
   - $\partial H_\theta / \partial p$ and $\partial H_\theta / \partial q$ via autograd.
   - Loss = mean over all samples of $[(\partial H_\theta/\partial p - \dot{q})^2 + (\partial H_\theta/\partial q + \dot{p})^2]$.
   - Add L2 weight decay term: $10^{-4} \times \sum_{\text{all weights}} w_i^2$ (sum of squares of all parameters, not divided by count).
   *Depends on step 2 for the model's autograd graph.*

4. **Train the model.** Use Adam optimizer with lr=1e-3, full batch (all 750 training points). Train for exactly 2000 gradient steps. At each step: zero gradients, compute HNN loss (step 3), backpropagate, optimizer.step(). *Depends on steps 1 (data) and 3 (loss).*

5. **Evaluate and extract the final scalar.** After training completes (2000 steps), compute the HNN loss (Equation 3 only, *without* the weight decay term) on the full training set of 750 points. Multiply this scalar by $10^3$. Write out this product as `candidate_result`. Specifically: `candidate_result` = 1000 × mean_over_training_samples[ (∂H_θ/∂p − q̇)² + (∂H_θ/∂q + ṗ)² ] evaluated at the final trained parameters on the 750 noisy training observations with their analytic derivative targets. *Depends on step 4 for trained weights and step 1 for the training data.*

## Assumptions

- **Time span for trajectories:** The paper states 30 observations per trajectory but does not specify the time interval. We assume $t \in [0, 2\pi]$ (one full oscillation period for $k=m=1$), with 30 equally-spaced points. This is a natural choice for a periodic system and consistent with the phase-space plots in Figure 1 showing roughly closed orbits.

- **Noise interpretation:** The paper writes "Gaussian noise with standard deviation σ² = 0.1." We interpret this as σ = 0.1 (standard deviation), not σ² = 0.1 (variance), because the notation is ambiguous and σ = 0.1 is more standard for this scale of problem. If it were variance = 0.1, then σ ≈ 0.316, which would be very large relative to the signal range.

- **Loss is mean, not sum:** The L2 loss in Equation 3 uses ‖·‖² notation. We assume this is averaged (mean) over all training samples, consistent with standard PyTorch `MSELoss(reduction='mean')` practice and the magnitude of reported values (~0.037 raw loss).

- **Weight decay implementation:** The paper states weight decay of 10⁻⁴ for Tasks 1–3. We assume this is implemented as an L2 penalty added to the loss (sum of squared weights × 10⁻⁴), or equivalently via Adam's `weight_decay` parameter. The reported "train loss" in Table 1 is assumed to be the HNN loss component only (without the weight decay term), as is standard practice when reporting task loss.

- **Number of trials / confidence intervals:** Table 1 reports "37 ± 2" suggesting multiple random seeds were used. We assume a single training run is sufficient to land within tolerance of the expected value, given the ±2 (×10⁻³) confidence interval.

- **Analytic derivatives from noisy data:** The targets $\dot{q} = p$ and $\dot{p} = -q$ are computed from the noisy observations (not the clean underlying trajectory), since the paper states "we used analytic time derivatives as the targets" and the model only sees noisy data.

- **No L-BFGS or second-order optimizer needed:** The paper explicitly states Adam optimizer with lr=10⁻³ for Tasks 1–3. No warm-start schedule with a second-order optimizer is required.