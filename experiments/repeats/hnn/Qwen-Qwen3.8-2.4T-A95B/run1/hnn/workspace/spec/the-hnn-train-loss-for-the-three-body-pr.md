## Equations / algorithm

### Three-body problem setup

The three-body problem consists of three point masses interacting gravitationally in 2D. Set all masses m₁ = m₂ = m₃ = 1 and gravitational constant g = 1. The state vector is (q, p) where q ∈ ℝ¹² contains the x,y positions of all three bodies and p ∈ ℝ¹² contains the x,y momenta. The Hamiltonian is:

H(q,p) = Σᵢ |pᵢ|²/(2mᵢ) − Σᵢ<ⱼ g·mᵢ·mⱼ/|qᵢ − qⱼ|

### HNN loss (Equation 3)

The HNN parameterizes H_θ(q,p) as a scalar-output neural network. The training loss is:

L_HNN = ‖∂H_θ/∂p − ∂q/∂t‖² + ‖∂H_θ/∂q + ∂p/∂t‖²

where ∂q/∂t and ∂p/∂t are the target time derivatives (computed analytically or via finite differences from the trajectory data). The norms are L2 (sum of squared errors over all components, then averaged over the batch).

### Network architecture

- Input: 12-dimensional vector (q₁ₓ, q₁ᵧ, q₂ₓ, q₂ᵧ, q₃ₓ, q₃ᵧ, p₁ₓ, p₁ᵧ, p₂ₓ, p₂ᵧ, p₃ₓ, p₃ᵧ)
- Output: 1 scalar (the Hamiltonian value)
- 3 fully-connected layers, 200 hidden units per layer
- tanh activations
- No weight decay (Appendix B states weight decay was not used for the two-body task and results did not change significantly; assume same for three-body)

### Data generation

- Generate 1000 three-body trajectories (analogous to the two-body setup in Section 4.1)
- Initialize with center of mass at origin, total momentum zero
- Use fourth-order Runge-Kutta integration (scipy.integrate.solve_ivp, rtol=1e-9) to produce 200 trajectories of 50 observations each
- Perform 80/20% train/test split over trajectories (160 train, 40 test)
- Initial conditions: near-circular configurations with Gaussian noise added to velocities for diversity (σ² = 0.05 scaling factor, as in two-body)

### Training procedure

- Optimizer: Adam with learning rate 10⁻³
- Batch size: 200
- Train for 10,000 gradient steps (same as two-body, Section 4.1)
- Full-batch within each mini-batch of 200 samples

### Training schedule (operational)

Since the paper states Adam optimizer with 10,000 gradient steps and does not mention L-BFGS or a second-order optimizer for this task, use Adam throughout:

1. **Adam phase**: 10,000 steps at learning rate 10⁻³, batch size 200.
2. No second-order phase is required; the paper explicitly uses Adam for all tasks in Sections 3–4.

### Metric computation

After training, compute the L2 train loss over the entire training set:

L_train = (1/N_train) Σᵢ [ ‖∂H_θ/∂pᵢ − (∂q/∂t)ᵢ‖² + ‖∂H_θ/∂qᵢ + (∂p/∂t)ᵢ‖² ]

where N_train is the total number of training observations (160 trajectories × 50 observations = 8000 points). The reported value in Table 2 is this loss multiplied by 10².

## Build order

1. **Implement the three-body ODE system.** Write the equations of motion for three gravitationally interacting point masses in 2D with g=1, m₁=m₂=m₃=1. This produces dq/dt and dp/dt given (q,p). Without this, no data can be generated.

2. **Generate initial conditions.** Sample 1000 initial configurations with center of mass at origin, total momentum zero, and near-circular orbital arrangements. Add Gaussian noise (σ²=0.05 scaling) to initial velocities. Select 200 of these that produce stable trajectories over the integration window. Depends on step 1 for validation that orbits are physically reasonable.

3. **Integrate trajectories.** Use scipy.integrate.solve_ivp with method='RK45' (fourth-order Runge-Kutta) and rtol=1e-9 to integrate each of the 200 selected initial conditions for 50 evenly-spaced observation times. Record (q, p, dq/dt, dp/dt) at each time step. Depends on steps 1 and 2.

4. **Split data.** Perform an 80/20 train/test split over trajectories: 160 trajectories for training (8000 observations), 40 for testing (2000 observations). Depends on step 3.

5. **Build the HNN model.** Construct a fully-connected neural network: input dim 12 → 200 units (tanh) → 200 units (tanh) → 200 units (tanh) → output dim 1. The forward pass computes H_θ(q,p). Use automatic differentiation to compute ∂H_θ/∂q and ∂H_θ/∂p. Depends on nothing from previous steps architecturally, but needs step 4 data to train.

6. **Implement the HNN loss.** Given a batch of (q, p, dq/dt, dp/dt), compute L = mean(‖∂H_θ/∂p − dq/dt‖² + ‖∂H_θ/∂q + dp/dt‖²) where the norm is over the 12-dimensional vectors for each sample, then averaged over the batch. Depends on step 5.

7. **Train the HNN.** Use Adam optimizer with lr=1e-3, batch_size=200, for 10,000 gradient steps on the training set from step 4. No weight decay. Depends on steps 4, 5, 6.

8. **Compute the final train loss.** After training completes, evaluate the HNN loss (step 6) over the entire training set (all 8000 observations) in one pass. Multiply the resulting scalar by 10². Write this single scalar as `candidate_result`. This is the mean per-sample L2 loss of the HNN on the training data, scaled by 100, matching the "Train loss" column for "HNN" in Table 2 for task "4b: Three body". Depends on step 7.

## Assumptions

- **Three-body initial conditions**: The paper does not explicitly describe the three-body data generation beyond saying it follows the two-body setup. We assume the same methodology: near-circular configurations, center of mass zero, total momentum zero, Gaussian noise σ²=0.05 on velocities, 200 trajectories of 50 observations, 80/20 split.

- **No weight decay**: Appendix B states no weight decay was used for the two-body problem. We assume the same for three-body since it is described as "the same set of experiments."

- **Optimizer is Adam only**: The paper states Adam with lr=1e-3 for all tasks in Sections 3–4. No L-BFGS or second-order optimizer is mentioned. We use Adam for all 10,000 steps.

- **Loss is mean over samples**: The L2 loss is computed as the mean squared error over all training observations (averaging over the batch dimension), consistent with standard PyTorch/TensorFlow reduction='mean' behavior.

- **Number of training steps**: 10,000 gradient steps, same as the two-body problem (Section 4.1), since the three-body is described as "the same set of experiments."

- **Batch size**: 200, same as two-body.

- **The ×10² scaling**: Table 2 states "All values are multiplied by 10²." The raw loss is multiplied by 100 to produce the reported number.

- **Finite difference vs analytic derivatives**: The paper says "Where possible, we used analytic time derivatives as the targets." For the three-body problem, analytic derivatives are available from the equations of motion, so we use those directly rather than finite differences.

- **Random seed and confidence intervals**: Table 2 reports 8.0±2, suggesting multiple runs. We perform a single run; the tolerance in the acceptance rule should accommodate run-to-run variance.