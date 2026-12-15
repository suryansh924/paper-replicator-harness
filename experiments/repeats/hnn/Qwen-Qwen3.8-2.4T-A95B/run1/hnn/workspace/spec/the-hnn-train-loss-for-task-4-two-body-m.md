## Equations / algorithm

### Two-body Hamiltonian

The system Hamiltonian (Equation 6 in the paper) is:

$$H = \frac{|\mathbf{p}_{CM}|^2}{m_1+m_2} + \frac{|\mathbf{p}_1|^2 + |\mathbf{p}_2|^2}{2\mu} + \frac{g\,m_1 m_2}{|\mathbf{q}_1 - \mathbf{q}_2|}$$

with $m_1 = m_2 = g = 1$, center-of-mass momentum $\mathbf{p}_{CM} = \mathbf{0}$, and reduced mass $\mu = m_1 m_2/(m_1+m_2) = 0.5$. The state vector is 8-dimensional: $(q_{1x}, q_{1y}, q_{2x}, q_{2y}, p_{1x}, p_{1y}, p_{2x}, p_{2y})$.

### HNN loss (Equation 3)

$$\mathcal{L}_{HNN} = \left\|\frac{\partial H_\theta}{\partial \mathbf{p}} - \frac{\partial \mathbf{q}}{\partial t}\right\|^2 + \left\|\frac{\partial H_\theta}{\partial \mathbf{q}} + \frac{\partial \mathbf{p}}{\partial t}\right\|^2$$

where $H_\theta$ is the neural-network-predicted scalar Hamiltonian, and the partial derivatives are computed via automatic differentiation through the network. The targets $\partial\mathbf{q}/\partial t$ and $\partial\mathbf{p}/\partial t$ are analytic time derivatives computed from the true Hamiltonian.

### Data generation

1. Generate 1000 candidate initial conditions with center of mass at origin, total momentum zero, and separation radius $r = \|\mathbf{q}_2 - \mathbf{q}_1\|$ drawn uniformly from $[0.5, 1.5]$.
2. Compute the velocity for a perfectly circular orbit at radius $r$: $v = \sqrt{g(m_1+m_2)/r}$ (with $g=m_1=m_2=1$, $v=\sqrt{2/r}$). Assign equal and opposite velocities perpendicular to the separation vector.
3. Add Gaussian noise with variance $\sigma^2 = 0.05$ (i.e. std $\approx 0.2236$) to the initial velocities.
4. Integrate each surviving trajectory using 4th-order Runge-Kutta (`scipy.integrate.solve_ivp`, method `'RK45'` or explicit `'RK4'` with error tolerance $10^{-9}$) to produce 50 observations per trajectory.
5. Keep 200 trajectories. Perform an 80/20 train/test split over trajectories (160 train, 40 test).

### Network architecture

- Input: 8-dimensional state vector $(q_{1x}, q_{1y}, q_{2x}, q_{2y}, p_{1x}, p_{1y}, p_{2x}, p_{2y})$
- Three fully-connected hidden layers, each with 200 units and `tanh` activation.
- Output: single scalar $H_\theta$.
- No weight decay (Appendix B states weight decay was not used for Task 4).

### Training procedure

- Optimizer: Adam with learning rate $10^{-3}$.
- Batch size: 200.
- Total gradient steps: 10,000.
- Full training set size: 160 trajectories × 50 observations = 8,000 samples. Each batch of 200 is drawn from this set.
- The loss is the L2 (mean-squared) HNN loss from Equation 3, computed over the batch.

### Reported metric

Table 1 reports values multiplied by $10^3$ unless otherwise noted. Task 4 (Two body) carries an additional annotation **(×10⁶)**, meaning the tabulated numbers for Task 4 are the raw values multiplied by $10^6$ (overriding the default $10^3$). The HNN train loss entry for Task 4 is **3.0 ± 0.1** under this ×10⁶ scaling.

Therefore:

$$\text{candidate\_result} = \mathcal{L}_{HNN}^{\text{train}} \times 10^6$$

## Build order

1. **Implement the two-body ODE.** Write a function that, given the 8-d state vector and parameters $m_1=m_2=g=1$, returns $\dot{\mathbf{q}}$ and $\dot{\mathbf{p}}$ from the analytic Hamiltonian (Eq. 6). This is needed before any data can be generated.

2. **Generate initial conditions.** Sample 1000 initial states: center of mass at origin, total momentum zero, radius $r \sim U[0.5,1.5]$, circular-orbit velocity plus Gaussian noise with $\sigma^2=0.05$ on velocity components. Depends on step 1 for the velocity formula.

3. **Integrate trajectories.** Use `scipy.integrate.solve_ivp` with RK45 and `rtol=1e-9, atol=1e-9` to integrate each initial condition for 50 evenly-spaced time steps. Discard any trajectory that diverges or fails to integrate. Keep 200 valid trajectories. Depends on steps 1–2.

4. **Compute analytic time-derivative targets.** For every observation in every trajectory, compute $\partial\mathbf{q}/\partial t$ and $\partial\mathbf{p}/\partial t$ analytically from the Hamiltonian (Eq. 6). These serve as supervision targets. Depends on step 3.

5. **Split data.** Perform an 80/20 split over trajectories: 160 for training (8,000 samples), 40 for testing (2,000 samples). Depends on steps 3–4.

6. **Build the HNN model.** Construct a fully-connected network: input dim 8 → 200 tanh → 200 tanh → 200 tanh → output dim 1. No weight decay. Depends on nothing from previous steps architecturally, but will consume data from step 5.

7. **Implement the HNN loss.** Given a batch of states and their analytic derivative targets, compute $H_\theta$ via forward pass, then use automatic differentiation (e.g. `torch.autograd.grad`) to obtain $\partial H_\theta/\partial \mathbf{q}$ and $\partial H_\theta/\partial \mathbf{p}$. Form the L2 loss per Equation 3. Depends on step 6.

8. **Train the HNN.** Use Adam optimizer with lr = $10^{-3}$, batch size 200, for 10,000 gradient steps on the training set. Because the paper uses Adam (a first-order optimizer) as its sole optimizer for this task, no L-BFGS warm-start schedule is needed. Log the training loss at the final step. Depends on steps 5, 7.

9. **Compute the final train loss.** After 10,000 steps, evaluate the HNN L2 loss (Equation 3) over the entire training set (all 8,000 samples) in a single forward pass (no gradient noise from mini-batching). This gives the raw scalar $\mathcal{L}_{HNN}^{\text{train}}$. Depends on step 8.

10. **Produce `candidate_result`.** Multiply the raw HNN train loss from step 9 by $10^6$. Write out this single scalar as `candidate_result`. This is the value that Table 1 reports as 3.0 ± 0.1 for the HNN train loss column of Task 4 (Two body), where the ×10⁶ annotation on the task row replaces the default ×10³ multiplier stated in the table caption. Two engineers reading this step must both compute: (mean over all 8,000 training samples of the per-sample L2 HNN loss from Eq. 3) × 10⁶.

## Assumptions

- **Table scaling factor is ×10⁶, not ×10⁹.** The target claim text mentions 10⁹, but Table 1's annotation for Task 4 reads "(×10⁶)" and the caption states "All values are multiplied by 10³ unless noted otherwise." The ×10⁶ annotation overrides the default ×10³. Therefore the raw loss is multiplied by 10⁶ to recover the tabulated value of 3.0.
- **Loss is mean-squared (averaged over samples), not summed.** The paper says "L2 loss" and uses the notation $\|\cdot\|^2$. Standard practice in PyTorch/TensorFlow is to average over the batch. We assume the loss reported is the mean over all training samples.
- **The 50 observations per trajectory are evenly spaced in time.** The paper does not specify the total integration time or spacing. We assume 50 evenly-spaced points over whatever integration window produces stable near-circular orbits (a natural choice given the RK45 integrator with dense output).
- **Random seed and trajectory selection.** The paper reports mean ± std over multiple seeds (implied by the ± notation). We assume a single seed is sufficient to land within tolerance of 3.0, but the exact seed is not stated.
- **"1000 near-circular trajectories" then keep 200.** The paper says "generate a dataset of 1000 near-circular, two-body trajectories" and then "We used fourth-order Runge-Kutta integration to find 200 trajectories of 50 observations each." We interpret this as: 1000 initial conditions are generated, but only 200 successfully integrated trajectories are retained.
- **Adam is the sole optimizer.** Section 3.1 states Adam with lr 10⁻³. Section 4.1 says the training procedure is "identical to those described in Section 3 except this time we trained for 10,000 gradient steps and used a batch size of 200." No L-BFGS or second-order optimizer is mentioned for this task.
- **No weight decay.** Appendix B explicitly states: "We did not use weight decay on this task."
- **The ±0.1 uncertainty in Table 4 HNN train loss suggests results are averaged over ~10 random seeds** (consistent with Figure B.2 showing seeds 0–11). A single run should produce a value within the tolerance of the reported mean.