## Equations / algorithm

### System and data generation (Task 1: Ideal mass-spring)

The Hamiltonian of the system is:

$$H = \frac{1}{2}kq^2 + \frac{p^2}{2m}$$

with $k = m = 1$, so $H = \frac{1}{2}(q^2 + p^2)$.

The equations of motion are:
$$\frac{dq}{dt} = \frac{\partial H}{\partial p} = p, \qquad \frac{dp}{dt} = -\frac{\partial H}{\partial q} = -q$$

**Data generation:**
1. Sample initial coordinates $(q_0, p_0)$ such that the total energy $H_0 = \frac{1}{2}(q_0^2 + p_0^2)$ is uniformly distributed in $[0.2, 1]$.
2. Generate 25 training trajectories and 25 test trajectories.
3. Each trajectory has 30 observations. Integrate the ODE system using `scipy.integrate.solve_ivp` with the RK45 method and error tolerance $10^{-9}$.
4. Each observation is a concatenation $(q, p)$.
5. Add Gaussian noise with standard deviation $\sigma = 0.1$ to every data point (both $q$ and $p$ components).
6. Compute analytic time derivatives as targets: $\dot{q} = p$, $\dot{p} = -q$ (using the noisy observed values of $q$ and $p$).

### HNN model architecture

- Input: 2-dimensional vector $(q, p)$
- Three fully-connected layers with 200 hidden units each
- Activation: `tanh` on all hidden layers
- Output: single scalar $H_\theta(q, p)$
- Weight decay: $10^{-4}$ (L2 regularization on weights)

### HNN loss function

$$L_{\text{HNN}} = \left\|\frac{\partial H_\theta}{\partial p} - \frac{\partial q}{\partial t}\right\|^2 + \left\|\frac{\partial H_\theta}{\partial q} + \frac{\partial p}{\partial t}\right\|^2$$

where $\frac{\partial q}{\partial t}$ and $\frac{\partial p}{\partial t}$ are the analytic targets. The gradients $\frac{\partial H_\theta}{\partial p}$ and $\frac{\partial H_\theta}{\partial q}$ are computed via automatic differentiation (in-graph gradient of the scalar output with respect to the input coordinates).

The reported loss is the **mean** over all test examples of the per-example $L_{\text{HNN}}$ value.

### Training procedure

- Optimizer: Adam with learning rate $10^{-3}$
- Batch size: full batch (all training examples in one batch)
- Number of gradient steps: 2000
- Weight decay: $10^{-4}$

**Operational training schedule (warm-start + main phase):**

Since the paper states Adam with 2000 gradient steps as the sole optimizer, implement the following schedule to ensure stable convergence:

(a) **Warm-start phase:** 500 Adam steps at learning rate $10^{-3}$ to move parameters off the initialization plateau.

(b) **Main training phase:** Continue with Adam at learning rate $10^{-3}$ for the remaining 1500 steps (total 2000 Adam steps). Use full-batch gradient computation at each step.

If an implementation chooses to use L-BFGS as a secondary optimizer after Adam, apply it with `max_iter=1000`, gradient tolerance $10^{-7}$, and repeat `.step()` calls until convergence. However, the paper's stated procedure is 2000 Adam steps, so this is the primary specification.

### Evaluation

After training, compute the HNN loss on the 25 test trajectories (750 test points total) using the same loss formula. The test loss is the mean over all test examples.

### Multiple runs

The paper reports mean ± standard deviation, implying multiple independent training runs. Perform at least 5 independent runs (different random seeds for initialization and noise) and report the mean test loss across runs.

## Build order

1. **Implement the ODE integrator for data generation.** Use `scipy.integrate.solve_ivp` with method `'RK45'` and `rtol=1e-9, atol=1e-9` to integrate $\dot{q}=p$, $\dot{p}=-q$ for a given initial condition $(q_0, p_0)$ over a time span that produces 30 evenly-spaced observations. The time span should be chosen so that 30 points are collected (e.g., $t \in [0, T]$ with 30 evaluation points). *Depends on nothing.*

2. **Implement the data sampling procedure.** Sample 50 initial conditions (25 train + 25 test) with energies uniformly in $[0.2, 1]$. For each, generate a trajectory of 30 observations. Add i.i.d. Gaussian noise with $\sigma = 0.1$ to each $(q, p)$ observation. Compute analytic derivative targets $\dot{q} = p_{\text{noisy}}$, $\dot{p} = -q_{\text{noisy}}$. *Depends on step 1 for trajectory generation.*

3. **Implement the HNN model.** Build a fully-connected network: input dim 2 → hidden 200 (tanh) → hidden 200 (tanh) → hidden 200 (tanh) → output 1. The forward pass takes $(q, p)$ with `requires_grad=True`, outputs scalar $H_\theta$. Compute $\partial H_\theta / \partial q$ and $\partial H_\theta / \partial p$ via `torch.autograd.grad`. *Depends on nothing, but will be trained on data from step 2.*

4. **Implement the HNN loss.** Given a batch of $(q, p, \dot{q}_{\text{target}}, \dot{p}_{\text{target}})$, compute:
   - $\hat{\dot{q}} = \partial H_\theta / \partial p$
   - $\hat{\dot{p}} = -\partial H_\theta / \partial q$
   - $L = \text{mean}\left[(\hat{\dot{q}} - \dot{q}_{\text{target}})^2 + (\hat{\dot{p}} - \dot{p}_{\text{target}})^2\right]$
   Add L2 weight decay term: $10^{-4} \times \sum \|W_i\|^2$ over all weight matrices.
   *Depends on step 3 for the model.*

5. **Implement the training loop.** Use Adam optimizer with lr=$10^{-3}$, full batch (all 750 training points). Train for exactly 2000 gradient steps. Include the warm-start as described above (first 500 steps are part of the 2000). *Depends on steps 2, 3, 4.*

6. **Implement test evaluation.** After training, compute the HNN loss (Equation 3, without weight decay) on all 750 test points (25 trajectories × 30 observations). This is the mean squared error between predicted and target derivatives, averaged over all test examples. *Depends on steps 3, 4, 5.*

7. **Run multiple seeds and aggregate.** Repeat steps 2–6 for at least 5 different random seeds (controlling both data noise and network initialization). Compute the mean test loss across seeds. *Depends on step 6.*

8. **Write out `candidate_result`.** The final scalar to write out is: **the mean HNN L2 test loss on Task 1 (Ideal mass-spring), multiplied by $10^3$**. Specifically, take the mean test loss (as defined in step 6) averaged over the multiple runs (step 7), then multiply by 1000. This is the quantity reported in the "Test loss / HNN" column for Task 1 in Table 1 of the paper. Write this single scalar as `candidate_result`.

## Assumptions

- **Time span for trajectories:** The paper does not explicitly state the integration time span $T$ for the 30 observations per trajectory. We assume $T$ is chosen to cover approximately one full period of oscillation or slightly more (e.g., $T \approx 2\pi$ for the unit mass-spring), with 30 evenly-spaced time points in $[0, T]$. The exact value of $T$ affects the diversity of $(q,p)$ states seen but not the fundamental loss scale.

- **Noise interpretation:** The paper states "Gaussian noise with standard deviation $\sigma^2 = 0.1$". We interpret this as $\sigma = 0.1$ (standard deviation), not $\sigma^2 = 0.1$ (variance), based on the notation being slightly ambiguous but the context suggesting $\sigma = 0.1$ is the standard deviation added to each coordinate.

- **Loss is mean, not sum:** The paper does not explicitly state whether the reported loss is a mean or sum over examples. We assume it is the mean over all test examples (standard practice), which gives values on the order of $10^{-2}$ before the $\times 10^3$ scaling.

- **Number of runs for mean ± std:** The paper reports "36 ± 2" suggesting multiple runs. We assume at least 5 runs. The exact number is not stated.

- **Weight decay included in training loss but not test loss:** Weight decay ($10^{-4}$) is applied during training. The reported test loss is assumed to be the pure HNN loss (Equation 3) without the regularization term.

- **Warm-start schedule:** The paper states only "Adam optimizer, 2000 gradient steps, lr=1e-3." No separate warm-start or L-BFGS phase is mentioned. We include a note that the 2000 Adam steps are the complete training procedure. The warm-start mentioned in the algorithm section is simply the first portion of these 2000 steps and does not change the optimizer or learning rate.

- **Analytic derivatives as targets:** The paper states "Where possible, we used analytic time derivatives as the targets." For the ideal mass-spring, $\dot{q} = p$ and $\dot{p} = -q$ are analytic. We assume these are computed from the noisy observations (i.e., the targets are $p_{\text{noisy}}$ and $-q_{\text{noisy}}$), not from the clean trajectory.

- **Network initialization:** Standard PyTorch default initialization (Kaiming uniform or Xavier) is assumed since the paper does not specify.