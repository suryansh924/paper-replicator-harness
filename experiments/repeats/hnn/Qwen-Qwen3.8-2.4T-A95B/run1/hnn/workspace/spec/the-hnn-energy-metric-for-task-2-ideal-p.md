## Equations / algorithm

### System definition (Task 2: Ideal Pendulum)

The true Hamiltonian is:

$$H(q,p) = 2mgl(1-\cos q) + \frac{l^2 p^2}{2m}$$

with parameters $m = 1$, $l = 1$, $g = 3$, giving:

$$H_{\text{true}}(q,p) = 6(1-\cos q) + \frac{p^2}{2}$$

Hamilton's equations of motion:

$$\dot{q} = \frac{\partial H}{\partial p} = p, \qquad \dot{p} = -\frac{\partial H}{\partial q} = -6\sin q$$

### Data generation

1. Sample initial coordinates $(q_0, p_0)$ such that $H_{\text{true}}(q_0,p_0)$ is uniformly distributed in $[1.3, 2.3]$.
2. Generate 25 training trajectories and 25 test trajectories, each with 30 observations.
3. Integrate the true dynamics using RK4 (`scipy.integrate.solve_ivp`, method `'RK45'` or `'DOP853'` with `rtol=1e-9`, `atol=1e-9`) to produce the ground-truth trajectories.
4. Add Gaussian noise with standard deviation $\sigma = 0.1$ to every data point (both $q$ and $p$ components).
5. Compute analytic time derivatives as targets: $\dot{q} = p$, $\dot{p} = -6\sin q$ (evaluated at the *noisy* observed coordinates).

### HNN architecture

- Input: 2-dimensional vector $(q, p)$.
- Three fully-connected hidden layers, each with 200 units and `tanh` activation.
- Output: single scalar $H_\theta(q,p)$.
- Weight decay: $10^{-4}$ (L2 regularization on all weights).

### HNN loss (Equation 3)

$$\mathcal{L}_{\text{HNN}} = \left\|\frac{\partial H_\theta}{\partial p} - \dot{q}\right\|^2 + \left\|\frac{\partial H_\theta}{\partial q} + \dot{p}\right\|^2$$

where $\dot{q}$ and $\dot{p}$ are the analytic targets. Gradients $\partial H_\theta/\partial q$ and $\partial H_\theta/\partial p$ are computed via automatic differentiation (in-graph gradient of the scalar output w.r.t. the 2-D input).

### Training procedure

- Optimizer: Adam with learning rate $10^{-3}$.
- Batch size: full batch (all training examples in one batch).
- Number of gradient steps: 2000.
- Weight decay $10^{-4}$ added to the loss.

Since the paper uses Adam (a first-order optimizer) for 2000 steps as its sole training procedure, no L-BFGS warm-start schedule is needed. Train with Adam for exactly 2000 full-batch gradient steps.

### Energy metric computation (Section 3.1)

After training, compute the energy metric as follows:

1. **Select a random test point**: Pick one observation $(q_{\text{init}}, p_{\text{init}})$ from the test set (a random test trajectory and a random time index within it).

2. **Integrate the HNN dynamics** from $(q_{\text{init}}, p_{\text{init}})$ using Hamilton's equations with the learned $H_\theta$:

$$\dot{q} = \frac{\partial H_\theta}{\partial p}, \qquad \dot{p} = -\frac{\partial H_\theta}{\partial q}$$

   Use `scipy.integrate.solve_ivp` with the RK45 method (fourth-order Runge-Kutta) and error tolerance set to $10^{-9}$ (`rtol=1e-9`, `atol=1e-9`). Integrate over the same time span as the test trajectory (30 observations; the time spacing between observations should match that used in data generation).

3. **Along the HNN-predicted trajectory** $(q_{\text{pred}}(t_i), p_{\text{pred}}(t_i))$ at each output time step $t_i$, compute:
   - The HNN-conserved quantity: $H_\theta(q_{\text{pred}}(t_i), p_{\text{pred}}(t_i))$
   - The true total energy evaluated at the *model-predicted* state: $E_{\text{true}}(t_i) = 6(1-\cos q_{\text{pred}}(t_i)) + \frac{p_{\text{pred}}(t_i)^2}{2}$

4. **Compute MSE** between these two sequences:

$$\text{Energy MSE} = \frac{1}{N}\sum_{i=1}^{N}\left(H_\theta(q_{\text{pred}}(t_i), p_{\text{pred}}(t_i)) - E_{\text{true}}(t_i)\right)^2$$

   where $N$ is the number of integration output points.

5. **Average over test trajectories**: Repeat steps 1–4 for each of the 25 test trajectories (starting from a random point in each), and average the MSE values.

6. **Report**: Multiply the averaged energy MSE by $10^3$.

### Note on the energy metric interpretation

The paper states: "we integrated our models according to Equation 1 starting from a random test point. Then we used MSE to measure how much a given model's dynamics diverged from the ground truth." Figure 2 (columns 3 and 4) shows the HNN-conserved quantity and total energy plotted as functions of time on the *same* (model-predicted) trajectory. The MSE is between $H_\theta$ evaluated along the model's own integrated trajectory and the true Hamiltonian $H_{\text{true}}$ evaluated at those same model-predicted states. This measures how well the learned conserved quantity tracks the true energy along the model's dynamics.

## Build order

1. **Implement the true pendulum dynamics and data generation.** Write a function that, given $(q_0, p_0)$, integrates $\dot{q}=p$, $\dot{p}=-6\sin q$ using `scipy.integrate.solve_ivp` (RK45, rtol=1e-9, atol=1e-9) for 30 time steps. Sample initial conditions so that $H_{\text{true}}(q_0,p_0) \in [1.3, 2.3]$ uniformly. Generate 25 train + 25 test trajectories. Add Gaussian noise $\sigma=0.1$ to all $(q,p)$ observations. Compute analytic derivatives $\dot{q}=p$, $\dot{p}=-6\sin q$ at the noisy coordinates as targets. *Depends on nothing prior.*

2. **Implement the HNN model.** Build a neural network (PyTorch or JAX) with input dim 2, three hidden layers of 200 units with tanh activation, output dim 1. Implement the forward pass to produce $H_\theta(q,p)$ and use `torch.autograd.grad` (or equivalent) to compute $\partial H_\theta/\partial q$ and $\partial H_\theta/\partial p$. *Depends on step 1 for the data format (input/output shapes).*

3. **Implement the HNN training loop.** Full-batch Adam optimizer, lr=$10^{-3}$, 2000 gradient steps. Loss = $\|\partial H_\theta/\partial p - \dot{q}\|^2 + \|\partial H_\theta/\partial q + \dot{p}\|^2 + 10^{-4}\|\theta\|^2$. Train on the 25 training trajectories (750 total observations). *Depends on step 1 (training data and targets) and step 2 (model and gradient computation). Skipping step 2 means no model to train.*

4. **Implement HNN dynamics integration.** Write an ODE right-hand-side function that, given $(q,p)$, computes $(\partial H_\theta/\partial p, -\partial H_\theta/\partial q)$ using the trained network. Integrate this ODE with `scipy.integrate.solve_ivp` (RK45, rtol=1e-9, atol=1e-9) from a given initial condition over the same time span as one test trajectory. *Depends on step 3 (trained weights). Without trained weights the integration produces meaningless dynamics.*

5. **Compute the energy metric for each test trajectory.** For each of the 25 test trajectories, pick a random observation as the initial condition. Integrate the HNN dynamics (step 4) over the trajectory's time span. At each output time point $(q_{\text{pred}}(t_i), p_{\text{pred}}(t_i))$, evaluate:
   - $H_\theta(q_{\text{pred}}(t_i), p_{\text{pred}}(t_i))$ (the HNN-conserved quantity)
   - $E_{\text{true}}(t_i) = 6(1-\cos q_{\text{pred}}(t_i)) + p_{\text{pred}}(t_i)^2/2$ (true Hamiltonian at the *predicted* state)
   
   Compute MSE between these two length-$N$ vectors. *Depends on step 4 (integrated trajectory) and step 3 (trained model for evaluating $H_\theta$). Skipping step 4 means no predicted trajectory to evaluate on.*

6. **Aggregate and produce the final scalar.** Average the 25 per-trajectory energy MSE values. Multiply the result by $10^3$. Write this single scalar as `candidate_result`. Specifically: `candidate_result` = $10^3 \times \frac{1}{25}\sum_{j=1}^{25} \text{MSE}_j$, where $\text{MSE}_j$ is the mean squared error between $H_\theta$ and $H_{\text{true}}$ evaluated along the HNN-integrated trajectory starting from a random point in test trajectory $j$. *Depends on step 5 (all 25 MSE values). This is the literal quantity reported in Table 1, Row 2, HNN Energy column.*

## Assumptions

- **Time span and spacing of trajectories**: The paper states 30 observations per trajectory but does not explicitly state the time spacing $\Delta t$ or total integration time. We assume a total integration time of $T = 30$ with $\Delta t = 1$ between consecutive observations (i.e., observations at $t = 0, 1, 2, \ldots, 29$), consistent with the pendulum period at the given energy range and the plots in Figure 2.

- **Random test point selection**: The paper says "a random test point" but does not specify whether this is one point per test trajectory or one point total. We assume one random starting point per test trajectory (25 total integrations), and the reported energy MSE is the average over these 25 trials, consistent with the ±5 uncertainty reported in Table 1.

- **Noise application to derivatives**: The paper says noise is added to every data point. We assume the analytic derivatives $\dot{q} = p$, $\dot{p} = -6\sin q$ are computed at the *noisy* coordinates (not the clean ones), since the model only sees noisy data.

- **Optimizer is Adam only (no L-BFGS)**: The paper explicitly states Adam with lr=$10^{-3}$ for 2000 gradient steps. No second-order optimizer or warm-start schedule is needed.

- **Weight decay**: The supplementary material states weight decay of $10^{-4}$ was used on the first three tasks. This is included in the loss.

- **MSE is between H_θ and H_true on the model-predicted trajectory**: Per the reviewer correction and Figure 2 (columns 3 and 4), both the HNN-conserved quantity and the true total energy are evaluated at the HNN-predicted states $(q_{\text{pred}}(t), p_{\text{pred}}(t))$, not at separately integrated ground-truth states.

- **Number of integration output points**: We assume the ODE integrator outputs at the same 30 time points as the original trajectory observations, so $N = 30$ in the MSE computation.

- **Random seed / multiple runs**: Table 1 reports 25 ± 5, suggesting multiple random seeds. The implementation should use a fixed seed for reproducibility but the metric is inherently stochastic due to random initialization and random test point selection. The tolerance acceptance rule accounts for this variance.