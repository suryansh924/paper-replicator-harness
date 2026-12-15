## Equations / algorithm

### System and data generation

The ideal mass-spring system has Hamiltonian:

$$H = \frac{1}{2}kq^2 + \frac{p^2}{2m}$$

with $k = m = 1$, giving the equations of motion:

$$\frac{dq}{dt} = \frac{\partial H}{\partial p} = p, \qquad \frac{dp}{dt} = -\frac{\partial H}{\partial q} = -q$$

Generate trajectories by integrating these ODEs with `scipy.integrate.solve_ivp` using the RK45 method with `rtol=1e-9, atol=1e-9`.

- Sample 50 initial conditions (25 train + 25 test trajectories) with total energies $E = \frac{1}{2}(q^2 + p^2)$ uniformly distributed in $[0.2, 1.0]$. For each sampled energy $E$, pick an angle $\theta \sim \text{Uniform}(0, 2\pi)$ and set $q_0 = \sqrt{2E}\cos\theta$, $p_0 = \sqrt{2E}\sin\theta$.
- Each trajectory has 30 observations. The time span for each trajectory should be chosen so that the 30 points are evenly spaced; use $t \in [0, T]$ with $T$ large enough to cover at least one full oscillation period ($2\pi$ for $k=m=1$). A reasonable choice is $T = 2\pi$ (one period) giving $\Delta t = 2\pi/29$.
- Add i.i.d. Gaussian noise with standard deviation $\sigma = 0.1$ to every coordinate of every observation (both $q$ and $p$ components).
- Each observation is the concatenation $(q, p)$, a 2-dimensional vector.
- Compute analytic time-derivative targets: $\dot{q} = p$, $\dot{p} = -q$ (from the true, noiseless dynamics evaluated at the noisy observed state).

### Baseline neural network architecture

- Input: 2-dimensional vector $(q, p)$.
- Three fully-connected hidden layers, each with 200 units and `tanh` activation.
- Output: 2-dimensional vector $(\hat{\dot{q}}, \hat{\dot{p}})$ (directly predicts time derivatives).
- Total layers: input → 200 → 200 → 200 → output(2). ("Three layers" refers to three hidden layers of 200 units each.)

### Loss function (baseline)

$$L_{\text{baseline}} = \left\| \hat{\dot{q}} - \dot{q} \right\|^2 + \left\| \hat{\dot{p}} - \dot{p} \right\|^2$$

This is the mean squared error (L2 loss) between the network's predicted derivatives and the analytic target derivatives, computed over all observations in the relevant set.

### Training procedure

- Optimizer: Adam with learning rate $10^{-3}$.
- Batch size: full batch (all training examples in one batch). Training set has 25 trajectories × 30 observations = 750 examples.
- Number of gradient steps: 2000.
- Weight decay: $10^{-4}$ (L2 regularization on weights, as stated in Appendix A for Tasks 1–3).
- No learning rate schedule is mentioned; use constant LR.

### Evaluation

After training for 2000 steps, compute the L2 test loss on the held-out test set (25 trajectories × 30 observations = 750 examples) using the same loss formula as training (MSE between predicted and analytic derivatives). The test loss is the mean over all test examples of the sum of squared errors across the two output dimensions.

The reported quantity in Table 1 is this test loss multiplied by $10^3$.

### Training schedule note

The paper uses Adam as the sole optimizer for Tasks 1–3 (Section 3.1). No L-BFGS or second-order optimizer is used here. The training is 2000 Adam steps at LR $10^{-3}$, full batch. No warm-start phase with a different optimizer is needed since Adam is the only optimizer specified.

## Build order

1. **Implement the ODE integrator for data generation.** Use `scipy.integrate.solve_ivp` with method `'RK45'`, `rtol=1e-9`, `atol=1e-9` to integrate $\dot{q}=p$, $\dot{p}=-q$ from sampled initial conditions. This step must come first because all subsequent steps depend on having trajectory data.

2. **Sample initial conditions and generate the dataset.** Draw 50 energies uniformly from $[0.2, 1.0]$, convert to $(q_0, p_0)$ via random angle, integrate each for 30 evenly-spaced time points over one period $[0, 2\pi]$. Add Gaussian noise with $\sigma = 0.1$ to all coordinates. Split into 25 train and 25 test trajectories. Compute analytic derivative targets $(\dot{q}, \dot{p}) = (p, -q)$ at each noisy observation. Without this step, there is no data to train on.

3. **Define the baseline neural network.** Build a fully-connected network: Linear(2, 200) → Tanh → Linear(200, 200) → Tanh → Linear(200, 200) → Tanh → Linear(200, 2). This depends on step 2 only for knowing the input/output dimensionality (2→2), but must be defined before training.

4. **Implement the training loop.** Use Adam optimizer with LR $10^{-3}$ and weight decay $10^{-4}$. Full-batch training over the 750 training examples. Run for exactly 2000 gradient steps. The loss at each step is the mean over all training examples of $\|\hat{\dot{q}} - \dot{q}\|^2 + \|\hat{\dot{p}} - \dot{p}\|^2$. This depends on steps 2 (data) and 3 (model).

5. **Evaluate on the test set and compute the final scalar.** After 2000 training steps, run the trained network on all 750 test observations. Compute the L2 test loss: the mean over all test examples of the sum of squared errors across both output dimensions, i.e., $\frac{1}{N_{\text{test}}} \sum_{i=1}^{N_{\text{test}}} \left[(\hat{\dot{q}}_i - \dot{q}_i)^2 + (\hat{\dot{p}}_i - \dot{p}_i)^2\right]$ where $N_{\text{test}} = 750$. Multiply this scalar by $10^3$. Write the result as `candidate_result`. This is the baseline test loss × 10³ for Task 1 (Ideal mass-spring), which is the single scalar that Table 1 reports in the "Test loss / Baseline" column for Task 1.

## Assumptions

- **Time span for trajectories:** The paper states 30 observations per trajectory but does not specify the total time duration. We assume one full oscillation period $T = 2\pi$ (natural for $k=m=1$), giving evenly-spaced points. The loss value depends on the distribution of $(q,p)$ states seen, which is determined by the energy range and noise, not strongly by the exact time span (since the system is periodic).

- **Noise interpretation:** The paper writes "Gaussian noise with standard deviation $\sigma^2 = 0.1$". This is ambiguous: $\sigma^2 = 0.1$ could mean variance 0.1 (std ≈ 0.316) or it could be a notational slip meaning $\sigma = 0.1$. We interpret it as standard deviation $\sigma = 0.1$ (i.e., noise variance = 0.01), consistent with the notation being used loosely and with the scale of the data (energies in [0.2, 1.0] imply coordinates of order ~1).

- **Derivative targets at noisy vs. clean states:** The paper says "we used analytic time derivatives as the targets." We compute $\dot{q} = p$ and $\dot{p} = -q$ at the *noisy* observed coordinates (since those are the inputs to the network). An alternative would be to use the clean (pre-noise) derivatives, but using the noisy-state derivatives is more natural for a supervised regression setup.

- **Loss aggregation (mean vs. sum):** The paper says "L2 loss" without specifying mean vs. sum over examples. We use the mean over all test examples (standard practice in PyTorch's `nn.MSELoss` with default reduction). The reported value of 37×10⁻³ ≈ 0.037 is consistent with a per-example mean given the noise floor of σ=0.1.

- **Number of hidden layers:** The paper says "three layers, 200 hidden units." We interpret this as three hidden layers of 200 units each (input layer and output layer not counted). This is the most common reading in the neural network literature.

- **Weight decay implementation:** Appendix A states weight decay of $10^{-4}$ for Tasks 1–3. We implement this via the `weight_decay` parameter of the Adam optimizer (L2 penalty on all weight matrices, not biases, following standard PyTorch convention where `weight_decay` applies to all parameters passed to the optimizer).

- **Random seed / multiple runs:** Table 1 reports "37 ± 2", indicating multiple runs. The implementation should perform multiple independent training runs (e.g., 5–10) with different random seeds and report the mean test loss × 10³. The `candidate_result` is the mean across runs.

- **Train/test split method:** The paper says 25 trajectories for training and 25 for testing. We assume a random split of the 50 generated trajectories into two equal sets (no temporal or energy-based stratification is mentioned).