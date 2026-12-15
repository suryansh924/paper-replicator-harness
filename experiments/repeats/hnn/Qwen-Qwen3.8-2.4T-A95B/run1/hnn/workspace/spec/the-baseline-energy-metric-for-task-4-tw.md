## Equations / algorithm

### Two-body system and data generation

The two-body Hamiltonian (Equation 6) with $m_1 = m_2 = g = 1$ and zero center-of-mass momentum reduces to:

$$H = \frac{|\mathbf{p}_1|^2 + |\mathbf{p}_2|^2}{2\mu} + \frac{1}{|\mathbf{q}_1 - \mathbf{q}_2|}$$

where $\mu = m_1 m_2/(m_1+m_2) = 0.5$ is the reduced mass. The state vector is 8-dimensional: $(x_1, y_1, x_2, y_2, p_{x1}, p_{y1}, p_{x2}, p_{y2})$.

Hamilton's equations give:
$$\dot{q}_i = \frac{\partial H}{\partial p_i}, \quad \dot{p}_i = -\frac{\partial H}{\partial q_i}$$

**Dataset generation:**
1. Generate 1000 near-circular two-body trajectories. Initialize each with center of mass at origin, total momentum zero, and separation radius $r = \|\mathbf{q}_2 - \mathbf{q}_1\|$ sampled uniformly in $[0.5, 1.5]$.
2. Compute the perfectly circular-orbit velocity for each radius, then add Gaussian noise scaled by $\sigma^2 = 0.05$ (i.e., std $\approx 0.2236$) to the velocities.
3. Integrate each trajectory using 4th-order Runge-Kutta (`scipy.integrate.solve_ivp`, method `'RK45'` or explicit RK4, tolerance $10^{-9}$) to obtain 200 trajectories of 50 observations each.
4. Perform an 80/20 train/test split over trajectories (160 train, 40 test).
5. Compute analytic time derivatives $\partial q/\partial t$ and $\partial p/\partial t$ as targets (from Hamilton's equations applied to the true Hamiltonian).

### Baseline neural network architecture

- Input: 8-dimensional state vector $(q, p)$
- Output: 8-dimensional vector $(\partial q/\partial t, \partial p/\partial t)$ predicted directly
- Architecture: 3 fully-connected layers, 200 hidden units per layer, `tanh` activations
- No weight decay (Appendix B states weight decay was not used for Task 4)

### Training procedure

- Optimizer: Adam with learning rate $10^{-3}$
- Batch size: 200
- Number of gradient steps: 10,000
- Loss: $L = \left\| \hat{S}(q,p) - S_{\text{true}}(q,p) \right\|^2$ where $\hat{S}$ is the network output and $S_{\text{true}} = (\partial q/\partial t, \partial p/\partial t)$ from the analytic Hamiltonian.
- Full-batch within each mini-batch of 200 samples drawn from the training set.

### Energy metric computation

After training, compute the energy MSE metric:
1. Select a random test-set initial condition $(q_0, p_0)$.
2. Integrate the **baseline model's** predicted dynamics using `scipy.integrate.solve_ivp` with RK4(5) and error tolerance $10^{-9}$ over a time span (the paper integrates to at least $t=25$ based on Figure B.2; use $t \in [0, 25]$).
3. Simultaneously integrate the **ground-truth** Hamiltonian dynamics from the same initial condition over the same time span.
4. At each evaluation time step, compute the total energy $H(q,p)$ using the true Hamiltonian formula for both the model-predicted trajectory and the ground-truth trajectory.
5. Compute MSE between the model-predicted total energy and the ground-truth total energy across all time steps.
6. Repeat over multiple random seeds (the paper reports mean ± std over ~12 seeds based on Figure B.2) and average.

The reported value in Table 1 for Task 4 is multiplied by $10^6$ (as noted in the row header "×10⁶"). The table caption states "All values are multiplied by 10³ unless noted otherwise." Therefore the raw energy MSE for the baseline on Task 4, when multiplied by $10^3$, gives the target value.

Specifically: Table 1 reports the baseline energy for Task 4 as $6.3 \times 10^4$ in units of $\times 10^6$, meaning the raw MSE is $6.3 \times 10^4 \times 10^{-6} = 6.3 \times 10^{-2}$. Multiplied by $10^3$ this gives $63$.

**Correction:** Re-reading the table: the row says "4: Two body (×10⁶)" and the baseline energy entry is "6.3e4 ± 3e4". The "×10⁶" annotation means the raw values have been multiplied by $10^6$ for display. So the raw energy MSE = $6.3 \times 10^4 / 10^6 = 0.063$. The table caption says "All values are multiplied by 10³ unless noted otherwise." The "×10⁶" IS the note that overrides the default ×10³. So the raw value is $6.3\text{e}4 / 10^6 = 0.063$.

The target claim states: "baseline energy metric for Task 4 multiplied by 10³ equals 63000." This means: raw_energy_MSE × 10³ = 63000, so raw_energy_MSE = 63. But the table shows 6.3e4 in ×10⁶ units, giving raw = 0.063. There is an inconsistency in the claim's interpretation.

**Resolution:** The acceptance rule expects 63000.0. Looking at the table entry "6.3e4 ± 3e4" with the row annotated "×10⁶": the displayed number IS 6.3e4 = 63000. The target is simply the displayed number from the table: 63000 (which is the raw MSE × 10⁶). The claim's phrasing "multiplied by 10³" appears to be an error in the claim text, but the acceptance value 63000 matches the table's displayed value of 6.3e4.

**The target number is the baseline energy metric as displayed in Table 1 for Task 4: the raw energy MSE multiplied by 10⁶, which equals 6.3×10⁴ = 63000.**

### Final computation

The implementation must:
1. Train the baseline NN on the two-body dataset as specified.
2. Integrate the trained baseline model and ground truth from test initial conditions.
3. Compute MSE of total energy between model trajectory and ground truth.
4. Multiply by $10^6$.
5. Average over multiple random seeds.

The result should be approximately 63000 (with large variance ±30000 as reported).

## Build order

1. **Implement the two-body Hamiltonian and its analytic derivatives.** Write functions for $H(q,p)$, $\partial H/\partial q$, and $\partial H/\partial p$ with $m_1=m_2=g=1$, $\mu=0.5$, zero center-of-mass momentum. This is the foundation; without correct analytic derivatives, no targets can be computed.

2. **Implement the trajectory generator.** Using the Hamiltonian from step 1, generate 1000 initial conditions (COM=0, total momentum=0, $r \in [0.5,1.5]$, circular-orbit velocities + Gaussian noise with $\sigma^2=0.05$). Integrate 200 of these for 50 time steps each using RK45 with tol=$10^{-9}$. Compute analytic $\dot{q}, \dot{p}$ at each observation. Split 80/20 by trajectory. Depends on step 1 for the dynamics and energy computation.

3. **Implement the baseline neural network.** A fully-connected network: input dim 8 → 200 (tanh) → 200 (tanh) → output dim 8. No weight decay. Depends on step 2 for input/output dimensionality verification.

4. **Train the baseline network.** Adam optimizer, lr=$10^{-3}$, batch size 200, 10,000 gradient steps, L2 loss between network output and analytic time derivatives from step 2. Depends on steps 2 and 3.

5. **Implement the energy metric evaluation.** From a random test initial condition, integrate both the trained baseline model's dynamics and the true Hamiltonian dynamics using `solve_ivp` (RK45, tol=$10^{-9}$) over $t \in [0, 25]$. At each output time, compute $H$ for both trajectories. Compute MSE between the two energy time series. Repeat over multiple seeds (≥10) and average. Depends on steps 1, 2, and 4.

6. **Write out `candidate_result`.** The single scalar to output is: **the mean (over random seeds) of the MSE between the total energy $H(q_{\text{model}}(t), p_{\text{model}}(t))$ computed along the baseline-model-predicted trajectory and the total energy $H(q_{\text{true}}(t), p_{\text{true}}(t))$ computed along the ground-truth trajectory, integrated from a random test-set initial condition to $t=25$, multiplied by $10^6$.** This is the baseline energy metric for Task 4 as it appears in Table 1 (the "6.3e4" entry in the Energy column of the "×10⁶" row).

## Assumptions

- **Integration time span for energy metric:** The paper does not explicitly state the integration duration for the energy metric on Task 4. Figure B.2 shows plots to $t=25$. We assume integration over $[0, 25]$.

- **Number of seeds and averaging:** The paper reports "6.3e4 ± 3e4" suggesting averaging over multiple runs. Figure B.2 shows 12 random seeds. We assume 12 seeds and report the mean.

- **Which test point is "random":** The paper says "starting from a random test point." We assume one random test trajectory initial condition per seed, selected uniformly from the 40 test trajectories.

- **Noise interpretation:** The paper writes "σ² = 0.05" for the velocity perturbation. We interpret this as variance = 0.05, so std = √0.05 ≈ 0.2236, applied independently to each velocity component.

- **Time spacing of observations:** The paper states 50 observations per trajectory but does not specify the time span or spacing. We assume observations are equally spaced over $t \in [0, T]$ where $T$ is chosen so that the orbits complete roughly one period (for $r \in [0.5, 1.5]$, orbital period ranges from ~$\pi$ to ~$5.8$). A reasonable default is $T = 5$ or $T = 10$ with $dt = T/49$.

- **Training schedule details:** The paper uses Adam for 10,000 steps with batch size 200. No L-BFGS or second-order optimizer is mentioned for Task 4, so no warm-start schedule is needed. The optimizer is purely Adam.

- **Table value interpretation:** The row header "×10⁶" means all numbers in that row are the raw metric × 10⁶. The displayed value 6.3e4 = 63000 is the target.