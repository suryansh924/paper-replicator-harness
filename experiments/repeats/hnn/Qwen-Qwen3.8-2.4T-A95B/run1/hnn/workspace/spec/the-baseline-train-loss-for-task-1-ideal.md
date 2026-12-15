## Equations / algorithm

### System and data generation

The ideal mass-spring system has Hamiltonian:

$$H = \frac{1}{2}kq^2 + \frac{p^2}{2m}$$

with $k = m = 1$, so $H = \frac{1}{2}(q^2 + p^2)$.

The equations of motion are:
$$\frac{dq}{dt} = \frac{\partial H}{\partial p} = p, \qquad \frac{dp}{dt} = -\frac{\partial H}{\partial q} = -q$$

**Data generation:**
1. Sample 25 training trajectories and 25 test trajectories. For each trajectory, sample an initial total energy $E_0$ uniformly from $[0.2, 1.0]$. Convert to initial coordinates: pick a random angle $\theta \sim U[0, 2\pi)$, then $q_0 = \sqrt{2E_0}\cos\theta$, $p_0 = \sqrt{2E_0}\sin\theta$.
2. Integrate each trajectory using `scipy.integrate.solve_ivp` with the RK45 method (fourth-order Runge-Kutta) and error tolerance `rtol=1e-9, atol=1e-9` to obtain 30 observations per trajectory. The time span and spacing should cover enough of the oscillation period to be representative (e.g., $t \in [0, T]$ with 30 evenly-spaced points; see Assumptions).
3. Each observation is the concatenation $(q, p)$.
4. Add i.i.d. Gaussian noise with standard deviation $\sigma = 0.1$ to every coordinate of every data point (both $q$ and $p$ components).
5. Compute analytic time-derivative targets: $\dot{q} = p$, $\dot{p} = -q$ (from the true, noiseless dynamics at the noisy observed coordinates — see Assumptions).

### Baseline neural network architecture

- Input: 2-dimensional vector $(q, p)$.
- Output: 2-dimensional vector $(\hat{\dot{q}}, \hat{\dot{p}})$.
- Architecture: 3 fully-connected layers, 200 hidden units per layer, `tanh` activations between layers. Concretely: Linear(2→200), tanh, Linear(200→200), tanh, Linear(200→2). No activation on the output layer.
- Weight decay: $10^{-4}$ (L2 regularization on all weights).

### Loss function (baseline)

$$\mathcal{L}_{\text{baseline}} = \left\| \hat{\dot{q}} - \dot{q}_{\text{target}} \right\|^2 + \left\| \hat{\dot{p}} - \dot{p}_{\text{target}} \right\|^2$$

This is the mean squared error (L2 loss) between the network's predicted derivatives and the analytic target derivatives, computed over the full training set (batch size = total number of training examples = 25 trajectories × 30 observations = 750 points).

### Training procedure

- Optimizer: Adam with learning rate $10^{-3}$.
- Batch size: full batch (all 750 training examples per step).
- Number of gradient steps: 2000.
- Weight decay: $10^{-4}$.

Since the paper uses Adam (a first-order optimizer) as its sole optimizer for Tasks 1–3, no L-BFGS warm-start schedule is needed. Train for exactly 2000 Adam steps.

### Metric computation

After training for 2000 steps, compute the **L2 train loss** on the full training set:

$$\mathcal{L}_{\text{train}} = \frac{1}{N}\sum_{i=1}^{N}\left[(\hat{\dot{q}}_i - \dot{q}_i)^2 + (\hat{\dot{p}}_i - \dot{p}_i)^2\right]$$

where $N = 750$ is the number of training data points. The reported value in Table 1 is this loss multiplied by $10^3$.

The paper reports $37 \pm 2$ (×10⁻³), indicating results are averaged over multiple random seeds. To reproduce, run the experiment over multiple seeds (e.g., 5–10) and report the mean.

## Build order

1. **Implement the ODE and data generation.** Write the mass-spring ODE ($\dot{q}=p$, $\dot{p}=-q$), sample 25 initial conditions with energies uniform in $[0.2, 1.0]$, integrate with `scipy.integrate.solve_ivp` (RK45, tol=1e-9) to get 30 observations per trajectory. Add Gaussian noise $\sigma=0.1$ to all coordinates. Compute analytic derivative targets at the noisy coordinates. *Depends on nothing.*

2. **Build the baseline neural network.** Construct a PyTorch (or equivalent) fully-connected network: Linear(2,200)→tanh→Linear(200,200)→tanh→Linear(200,2). *Depends on step 1 only for knowing input/output dimensionality (2→2).*

3. **Implement the training loop.** Use Adam optimizer with lr=1e-3, weight_decay=1e-4. Full-batch training over all 750 points for exactly 2000 gradient steps. Loss is MSE between predicted $(\hat{\dot{q}}, \hat{\dot{p}})$ and target $(\dot{q}, \dot{p})$. *Depends on steps 1 (data) and 2 (model).*

4. **Compute the final train loss.** After 2000 steps, evaluate the MSE loss on the training set (no gradient computation). Multiply the scalar loss by $10^3$. Repeat over multiple random seeds and average. *Depends on step 3 (trained model) and step 1 (training data).*

5. **Write out `candidate_result`.** The single scalar to output is: **the mean (over random seeds) of the full-batch MSE training loss of the baseline neural network on Task 1 (ideal mass-spring), multiplied by 10³**. Specifically, it is $10^3 \times \frac{1}{750}\sum_{i=1}^{750}\left[(\hat{\dot{q}}_i - p_i)^2 + (\hat{\dot{p}}_i + q_i)^2\right]$ evaluated on the noisy training data after 2000 Adam steps, averaged over seeds. This is the value that appears in the "Baseline" column under "Train loss" for Task 1 in Table 1.

## Assumptions

- **Time span for trajectory integration:** The paper does not explicitly state the total integration time or time spacing for the 30 observations per trajectory. We assume $t \in [0, 5]$ with 30 evenly-spaced points (spacing ≈ 0.172 s), which covers roughly 0.8 periods of the unit-frequency oscillator. This provides sufficient phase-space coverage without excessive temporal correlation.

- **Noise applied to coordinates, targets computed analytically:** The paper states Gaussian noise σ=0.1 is added to "every data point" and that "analytic time derivatives" are used as targets. We assume noise is added to the $(q,p)$ coordinates, and the derivative targets are computed analytically from the noisy coordinates (i.e., $\dot{q}_{\text{target}} = p_{\text{noisy}}$, $\dot{p}_{\text{target}} = -q_{\text{noisy}}$). Alternatively, targets could be the true (noiseless) derivatives; the difference is small relative to the ±2 tolerance.

- **Loss is mean (not sum) over data points:** The paper says "L2 train loss" and reports values ×10³. We assume the loss is the mean squared error over all 750 training points (standard PyTorch `nn.MSELoss` with `reduction='mean'`), not the sum.

- **Number of random seeds for averaging:** The paper reports 37±2, implying multiple runs. We assume at least 5 independent random seeds (different weight initializations and noise realizations) are used, and the mean is reported.

- **Weight initialization:** The paper does not specify the weight initialization scheme. We assume the default PyTorch initialization (Kaiming uniform for Linear layers).

- **Noise standard deviation interpretation:** The paper writes "σ² = 0.1". We interpret this as the standard deviation σ = 0.1 (not variance = 0.1), consistent with the notation being used loosely and the magnitude being reasonable for coordinates in [-1, 1].

- **Weight decay implementation:** Weight decay of 10⁻⁴ is applied via the Adam optimizer's `weight_decay` parameter (L2 penalty added to gradients), as is standard in PyTorch.