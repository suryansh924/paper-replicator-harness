## Equations / algorithm

### System definition (Task 1: Ideal mass-spring)

The Hamiltonian is:

$$H = \frac{1}{2}kq^2 + \frac{p^2}{2m}$$

with $k = m = 1$, so $H = \frac{1}{2}(q^2 + p^2)$.

Hamilton's equations give the true dynamics:
$$\dot{q} = \frac{\partial H}{\partial p} = p, \qquad \dot{p} = -\frac{\partial H}{\partial q} = -q$$

### Data generation

1. Sample initial coordinates $(q_0, p_0)$ such that the total energy $H_0 = \frac{1}{2}(q_0^2 + p_0^2)$ is uniformly distributed in $[0.2, 1]$.
2. Generate 25 training trajectories and 25 test trajectories. Each trajectory has 30 observations.
3. Integrate the true ODE ($\dot{q}=p$, $\dot{p}=-q$) from each initial condition to produce 30 evenly-spaced time points per trajectory. The paper does not state the exact time span; assume $t \in [0, 1]$ with 30 evenly-spaced points (i.e. $\Delta t = 1/29$).
4. Add i.i.d. Gaussian noise with standard deviation $\sigma = 0.1$ to every data point (both $q$ and $p$ components).
5. Each observation is the concatenation $(q, p)$. Compute analytic time derivatives $(\dot{q}, \dot{p}) = (p, -q)$ as targets (using the *noiseless* values for the targets, since the paper says "we used analytic time derivatives as the targets").

### Baseline NN architecture and training

- **Architecture**: Fully-connected network. Input: 2 (the vector $(q,p)$). Output: 2 (the vector $(\dot{q}, \dot{p})$). Three hidden layers, each with 200 units, tanh activations. (Interpretation: 3 hidden layers of width 200, plus input and output layers.)
- **Optimizer**: Adam, learning rate $10^{-3}$.
- **Batch size**: Full batch (all training examples at once: 25 trajectories × 30 observations = 750 samples).
- **Training steps**: 2000 gradient steps.
- **Weight decay**: $10^{-4}$ (stated in Appendix A for the first three tasks).
- **Loss**: L2 (mean squared error) between predicted $(\dot{q}, \dot{p})$ and analytic targets $(p, -q)$.

### Energy metric computation

1. Pick a random test point $(q_{\text{init}}, p_{\text{init}})$ from the test set.
2. Integrate the baseline NN's predicted dynamics forward in time using `scipy.integrate.solve_ivp` with method `'RK45'` (fourth-order Runge-Kutta) and error tolerance `rtol=1e-9, atol=1e-9`. The integration time span is not explicitly stated; assume $t \in [0, 1]$ matching the trajectory duration (or a longer span if needed to reproduce the reported magnitude — see gaps).
3. Simultaneously integrate the ground-truth dynamics ($\dot{q}=p$, $\dot{p}=-q$) from the same initial condition over the same time span.
4. At each evaluation time point, compute the total energy of the baseline NN's predicted trajectory: $E_{\text{pred}}(t) = \frac{1}{2}(q_{\text{pred}}(t)^2 + p_{\text{pred}}(t)^2)$.
5. Compute the total energy of the ground-truth trajectory: $E_{\text{true}}(t) = \frac{1}{2}(q_{\text{true}}(t)^2 + p_{\text{true}}(t)^2)$.
6. The energy metric is the MSE between $E_{\text{pred}}$ and $E_{\text{true}}$ over all evaluation time points:
$$\text{Energy MSE} = \frac{1}{T}\sum_{i=1}^{T}\left(E_{\text{pred}}(t_i) - E_{\text{true}}(t_i)\right)^2$$
7. Average this MSE over all test trajectories (or a random subset) and over multiple random seeds. The paper reports mean ± std, suggesting multiple random seeds were used.

### Reporting

The value reported in Table 1 is the energy MSE multiplied by $10^3$. The baseline entry for Task 1 is the quantity: $\text{Energy MSE} \times 10^3$.

## Build order

1. **Implement the true mass-spring ODE and data generation.** Write a function that, given an initial energy $H_0 \sim \text{Uniform}(0.2, 1)$, samples $(q_0, p_0)$ on the corresponding energy shell (e.g. sample angle $\theta \sim \text{Uniform}(0, 2\pi)$, set $q_0 = \sqrt{2H_0}\cos\theta$, $p_0 = \sqrt{2H_0}\sin\theta$), then integrates $\dot{q}=p, \dot{p}=-q$ for 30 time steps over $t\in[0,1]$. Generate 25 train + 25 test trajectories. Add Gaussian noise $\sigma=0.1$ to $(q,p)$ observations. Compute analytic targets $(\dot{q},\dot{p})=(p_{\text{clean}},-q_{\text{clean}})$ from the noiseless trajectory. *Depends on nothing.*

2. **Implement the baseline NN model.** Build a fully-connected network: input dim 2 → 200 → 200 → 200 → output dim 2, with tanh activations between hidden layers (and after the last hidden layer before the output, or no activation on the output layer — standard practice is no output activation). *Depends on step 1 for knowing input/output dimensions.*

3. **Implement the training loop.** Use Adam optimizer with lr=$10^{-3}$, L2 loss between network output and analytic derivative targets, full-batch (750 samples), weight decay $10^{-4}$, for exactly 2000 gradient steps. *Depends on steps 1 (data) and 2 (model).*

4. **Implement the energy-metric integration.** After training, for each test trajectory's initial point, integrate the trained baseline NN's dynamics using `scipy.integrate.solve_ivp(..., method='RK45', rtol=1e-9, atol=1e-9)` over the chosen time span. Simultaneously integrate the ground-truth ODE. Compute $E(t) = \frac{1}{2}(q^2+p^2)$ along both trajectories. *Depends on step 3 (trained model) and step 1 (ground-truth ODE).*

5. **Compute the energy MSE.** For each test trajectory, compute $\frac{1}{T}\sum_i (E_{\text{pred}}(t_i) - E_{\text{true}}(t_i))^2$. Average over all 25 test trajectories. Repeat over multiple random seeds (the paper reports ± std, suggesting ~5–10 seeds). *Depends on step 4.*

6. **Write out `candidate_result`.** The single scalar to output is: **the mean (over test trajectories and random seeds) of the MSE between the predicted total energy $\frac{1}{2}(q_{\text{pred}}^2 + p_{\text{pred}}^2)$ and the true total energy $\frac{1}{2}(q_{\text{true}}^2 + p_{\text{true}}^2)$ along integrated trajectories of the baseline NN on Task 1, multiplied by $10^3$.** This is the "Energy" column, "Baseline" row, Task 1 entry in Table 1, scaled by $10^3$ as stated in the table caption. *Depends on step 5.*

## Assumptions

- **Integration time span for the energy metric**: The paper does not state the duration over which the model is integrated to compute the energy MSE. We assume $t \in [0, 1]$ (matching the trajectory generation span). If the energy MSE is too small or too large, the span may need adjustment (e.g. $t \in [0, 5]$ or $[0, 10]$).
- **Number of hidden layers**: "Three layers, 200 hidden units" is interpreted as three hidden layers of width 200 each (total 5 layers including input and output). An alternative reading is 3 total layers (1 hidden layer of 200). We choose 3 hidden layers as the more common interpretation in this context.
- **Noise on targets**: The analytic time derivatives $(p, -q)$ are computed from the *noiseless* trajectory values, not the noisy observations. The paper says "we used analytic time derivatives as the targets," implying they come from the known ODE, not from finite differences of noisy data.
- **Number of random seeds**: The paper reports mean ± std but does not state how many seeds. We assume 5 seeds for the outer loop.
- **Output activation**: The output layer of the baseline NN has no activation (linear output), which is standard for regression.
- **Weight decay implementation**: Weight decay of $10^{-4}$ is applied as L2 regularization added to the loss (or equivalently as AdamW-style decoupled weight decay). We use L2 regularization on all weights.
- **Time spacing of observations**: 30 observations are evenly spaced over the trajectory duration. The exact duration is assumed to be $t=1$.
- **Energy metric averaging**: The energy MSE is averaged over all 25 test trajectories and then over seeds. Alternatively it may be computed from a single random test point per the paper's wording ("starting from a random test point"), but averaging over all test points is more consistent with reporting a mean ± std.