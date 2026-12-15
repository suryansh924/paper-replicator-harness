## Equations / algorithm

### System definition (Task 1: Ideal mass-spring)

The Hamiltonian is:

$$H(q,p) = \frac{1}{2}kq^2 + \frac{p^2}{2m}$$

with $k = m = 1$, so $H(q,p) = \frac{1}{2}(q^2 + p^2)$.

The equations of motion are:

$$\dot{q} = \frac{\partial H}{\partial p} = p, \qquad \dot{p} = -\frac{\partial H}{\partial q} = -q$$

### Data generation

1. Sample 25 training trajectories and 25 test trajectories. For each trajectory, sample an initial condition $(q_0, p_0)$ such that the total energy $H_0 = \frac{1}{2}(q_0^2 + p_0^2)$ is drawn uniformly from $[0.2, 1.0]$. The angle on the energy contour is drawn uniformly from $[0, 2\pi)$.
2. Each trajectory has 30 observations. Integrate the true ODE ($\dot{q}=p$, $\dot{p}=-q$) using `scipy.integrate.solve_ivp` with method `'RK45'` and `rtol=1e-9`, `atol=1e-9`. The time span and spacing of the 30 observations per trajectory must be chosen (see Assumptions); use `np.linspace(0, T, 30)` for the chosen `T`.
3. Add i.i.d. Gaussian noise with standard deviation $\sigma = 0.1$ to every coordinate of every observation (i.e., to both $q$ and $p$ at each time step).
4. Compute analytic time derivatives as targets: $\dot{q}_{\text{target}} = p_{\text{noisy}}$, $\dot{p}_{\text{target}} = -q_{\text{noisy}}$ (since $k=m=1$). These are the supervision signals for training.

### HNN architecture

- Input: 2-dimensional vector $(q, p)$.
- Three fully-connected layers with 200 hidden units each and `tanh` activations.
- Output: a single scalar $H_\theta(q, p)$.
- Weight decay (L2 regularization) coefficient: $10^{-4}$.

### HNN loss (Equation 3)

$$\mathcal{L}_{\text{HNN}} = \left\|\frac{\partial H_\theta}{\partial p} - \dot{q}\right\|^2 + \left\|\frac{\partial H_\theta}{\partial q} + \dot{p}\right\|^2$$

where $\dot{q}$ and $\dot{p}$ are the analytic targets from the data. The partial derivatives $\partial H_\theta / \partial p$ and $\partial H_\theta / \partial q$ are computed via automatic differentiation (in-graph gradient of the scalar output w.r.t. the 2-D input).

Add the weight-decay term: $\lambda \sum_i w_i^2$ with $\lambda = 10^{-4}$.

### Training procedure

- Optimizer: Adam with learning rate $10^{-3}$.
- Batch size: full batch (all training examples at once). With 25 trajectories × 30 observations = 750 training points.
- Number of gradient steps: 2000.
- Because the training set is small and the optimizer is first-order (Adam), no L-BFGS warm-start schedule is needed. Train for exactly 2000 Adam steps.

### Energy metric computation

After training, compute the energy MSE metric as follows:

1. Select a random test point $(q_0, p_0)$ from the test set.
2. Integrate the **HNN's learned dynamics** forward in time using `scipy.integrate.solve_ivp` with method `'RK45'` (fourth-order Runge-Kutta) and error tolerance `rtol=1e-9`, `atol=1e-9`. The HNN dynamics are:
   $$\dot{q} = \frac{\partial H_\theta}{\partial p}, \qquad \dot{p} = -\frac{\partial H_\theta}{\partial q}$$
   Integrate over the same time span as the test trajectories.
3. Integrate the **ground-truth dynamics** ($\dot{q}=p$, $\dot{p}=-q$) from the same initial point over the same time span with the same integrator settings.
4. At each of the 30 time steps, compute the total energy for both the HNN-predicted state and the ground-truth state:
   - Ground-truth energy: $E_{\text{true}}(t) = \frac{1}{2}(q_{\text{true}}(t)^2 + p_{\text{true}}(t)^2)$
   - HNN-predicted energy: $E_{\text{HNN}}(t) = \frac{1}{2}(q_{\text{HNN}}(t)^2 + p_{\text{HNN}}(t)^2)$
5. Compute the MSE between these two energy time series:
   $$\text{Energy MSE} = \frac{1}{30}\sum_{i=1}^{30}\left(E_{\text{HNN}}(t_i) - E_{\text{true}}(t_i)\right)^2$$
6. Average this Energy MSE over all test trajectories (or over multiple random test starting points) to get the final scalar.
7. Multiply the result by $10^3$ to match the table's reporting convention.

### Reporting

The paper reports mean ± standard deviation over multiple random seeds. The target value is the mean of the HNN energy metric × 10³ for Task 1.

## Build order

1. **Implement the true mass-spring ODE and data generation.** Write a function that, given an initial energy $H_0 \in [0.2, 1.0]$ and angle, produces $(q_0, p_0)$, then integrates $\dot{q}=p, \dot{p}=-q$ via `solve_ivp` (RK45, rtol=atol=1e-9) to produce 30 time steps. Add Gaussian noise $\sigma=0.1$ to all coordinates. Compute analytic derivative targets. Generate 25 train + 25 test trajectories. *Depends on nothing prior.*

2. **Implement the HNN model.** Build a 3-layer fully-connected network (input dim 2 → 200 → 200 → 200 → 1) with tanh activations. Implement the forward pass that outputs scalar $H_\theta(q,p)$, and use automatic differentiation to compute $\partial H_\theta/\partial q$ and $\partial H_\theta/\partial p$. *Depends on step 1 for knowing input/output dimensions.*

3. **Implement the HNN loss function.** Compute $\mathcal{L} = \|\partial H_\theta/\partial p - \dot{q}\|^2 + \|\partial H_\theta/\partial q + \dot{p}\|^2 + 10^{-4}\|w\|^2$ over the full batch. *Depends on step 2 for the model and step 1 for the targets.*

4. **Train the HNN.** Use Adam optimizer, lr=1e-3, full batch (750 points), for 2000 gradient steps. *Depends on steps 1–3.*

5. **Implement the energy metric evaluation.** For each test trajectory's initial point, integrate both the HNN dynamics (using the trained network's symplectic gradient) and the true dynamics forward over the trajectory time span using `solve_ivp` RK45 with rtol=atol=1e-9. At each of the 30 output time points, compute $E = \frac{1}{2}(q^2+p^2)$ for both. Compute MSE between the two energy series. Average over all 25 test trajectories. *Depends on step 4 for the trained model and step 1 for ground-truth dynamics.*

6. **Write out `candidate_result`.** The single scalar to output is: **the mean-squared-error between the HNN-predicted total energy time series and the ground-truth total energy time series, averaged over all test trajectories, multiplied by 10³**. Specifically, this is $10^3 \times \frac{1}{N_{\text{test}}}\sum_{j=1}^{N_{\text{test}}} \frac{1}{30}\sum_{i=1}^{30}(E_{\text{HNN},j}(t_i) - E_{\text{true},j}(t_i))^2$ where $N_{\text{test}}=25$. This is the HNN energy metric for Task 1 as reported in Table 1 (in units of ×10³).

## Assumptions

- **Trajectory time span**: The paper does not state the total integration time $T$ or the time spacing between the 30 observations per trajectory. We assume $T = 1.0$ second with observations at `np.linspace(0, 1, 30)` (i.e., $\Delta t \approx 0.0345$). This is a common choice for a unit-frequency oscillator and is consistent with the phase-space plots in Figure A.2(a) showing roughly one full orbit.

- **Energy metric averaging**: The paper says "we integrated our models according to Equation 1 starting from a random test point" (singular), but reports mean ± std. We assume the energy MSE is computed for each of the 25 test trajectories (starting from each trajectory's initial condition) and then averaged. The ± in the table likely reflects variation across random training seeds.

- **Noise interpretation**: The paper states "Gaussian noise with standard deviation σ² = 0.1." We interpret this as σ = 0.1 (standard deviation), not σ² = 0.1 (variance), since the notation is ambiguous but σ = 0.1 is more standard for this scale of problem and matches the visual noise level in Figure 1.

- **Random seed / multiple runs**: The paper reports mean ± std over what appear to be multiple random seeds. For a single-run reproduction, we accept that the result will fall within the reported tolerance. No specific seed is mandated.

- **Integration time span for energy metric**: We assume the energy metric integration uses the same time span as the data (i.e., the 30-observation window), since the paper says "starting from a random test point" and the metric measures divergence over the trajectory.

- **Weight decay**: The paper states weight decay of 10⁻⁴ was used on the first three tasks (Appendix A). We include this in the loss.

- **Optimizer is Adam only**: The paper explicitly states Adam optimizer with lr=1e-3 for 2000 steps. No L-BFGS or second-order optimizer is mentioned for Tasks 1–3, so no warm-start schedule is needed.