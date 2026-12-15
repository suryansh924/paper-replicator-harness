## Equations / algorithm

### Model architecture
A fully-connected neural network H_θ: ℝ² → ℝ with:
- Input layer: 2 units (q, p)
- Three hidden layers, each with 200 units and tanh activation
- Output layer: 1 unit (scalar Hamiltonian value)

### HNN loss (Equation 3)
Given a batch of observations {(q_i, p_i, dq/dt_i, dp/dt_i)}:

L_HNN = ‖∂H_θ/∂p − dq/dt‖² + ‖∂H_θ/∂q + dp/dt‖²

The partial derivatives ∂H_θ/∂p and ∂H_θ/∂q are computed via automatic differentiation (in-graph gradient of the scalar output with respect to the two input coordinates).

### Data: Task 3 – Real Pendulum
- Source: single-trajectory real pendulum dataset from Schmidt & Lipson (2009), Science 324(5923):81–85. The dataset is publicly available (Eureqa/Science supplementary data or the HNN GitHub repo at github.com/greydanus/hamiltonian-nn).
- The dataset consists of one trajectory of (q, p) readings from a real pendulum with small friction.
- Train/test split: first 4/5 of the trajectory (by time order) for training; last 1/5 for testing.
- Time derivatives dq/dt and dp/dt are computed via finite-difference approximation from adjacent observations in the trajectory (since analytic derivatives are unavailable for real data).

### Training procedure
- Optimizer: Adam with learning rate 10⁻³
- Batch size: full batch (all training examples in one batch)
- Number of gradient steps: 2000
- Weight decay: 10⁻⁴ (L2 regularization on all network weights)
- No learning-rate schedule is mentioned; use constant lr = 10⁻³ throughout.

### Warm-start + convergence schedule (operational detail)
The paper states Adam for 2000 steps as the sole optimizer. Because the loss landscape for HNNs (second-order derivatives through a tanh network) can be ill-conditioned, and to ensure reproducible convergence:

(a) **First-order warm-start**: Run Adam for 2000 steps at lr = 10⁻³ (this IS the paper's stated training). Use full-batch gradient steps.

(b) **Optional second-order polish (only if loss has not plateaued)**: After the 2000 Adam steps, if the training loss is still decreasing by more than 1% over the last 100 steps, switch to L-BFGS with max_iter = 5000, tolerance grad_tol = 1e-9, and call `.step()` in a loop until convergence or max_iter is reached. If the loss has already plateaued after Adam, skip this phase.

In practice, for this small dataset and 2000-step budget, the Adam phase alone should suffice. The L-BFGS polish is a safeguard.

### Metric computation
After training, compute the **L2 train loss** on the full training set:

L_train = (1/N_train) Σ_i [ (∂H_θ/∂p_i − dq_i/dt)² + (∂H_θ/∂q_i + dp_i/dt)² ]

where N_train is the number of training observations. This is the mean squared error over all training points of the two-component symplectic-gradient prediction vs. the finite-difference time derivatives.

The reported value in Table 1 is this L_train multiplied by 10³.

### Multiple seeds
Table 1 reports mean ± std over multiple random seeds. The target value 9.2 is the mean HNN train loss × 10³. To reproduce, run the training with multiple random initializations (the paper does not state the exact number of seeds; use at least 5) and report the mean.

## Build order

1. **Obtain the real pendulum dataset.** Download the single-trajectory (q, p) data from Schmidt & Lipson (2009). This is available in the supplementary materials of that Science paper or in the HNN GitHub repository (github.com/greydanus/hamiltonian-nn) under the data/experiments folder for Task 3. Verify the data is a 1D array of (q, p) pairs ordered in time. Without this step, nothing else can proceed.

2. **Compute finite-difference time derivatives.** From the ordered trajectory, compute dq/dt and dp/dt at each interior point using central finite differences: dq/dt_i ≈ (q_{i+1} − q_{i−1}) / (t_{i+1} − t_{i−1}), and similarly for p. Discard or handle boundary points (use forward/backward differences at endpoints). This depends on Step 1. Skipping this means the loss has no target.

3. **Split into train and test sets.** Take the first 4/5 of the trajectory points (by index/time) as training data and the last 1/5 as test data. This depends on Steps 1–2 (the derivatives must be computed before splitting so that boundary derivatives are correct). The split is temporal, not random.

4. **Build the HNN model.** Construct a fully-connected network: input dim 2 → 200 tanh → 200 tanh → 200 tanh → output dim 1. Use a standard framework (PyTorch or JAX). Initialize weights with the framework's default (e.g., Xavier/Glorot uniform). This depends on nothing from previous steps architecturally, but will be trained on Step 3 data.

5. **Implement the HNN loss function.** For a batch of (q, p, dq/dt, dp/dt):
   - Forward pass: H = model(q, p) → scalar
   - Compute ∂H/∂q and ∂H/∂p via autograd (create_graph=True in PyTorch)
   - Loss = mean[ (∂H/∂p − dq/dt)² + (∂H/∂q + dp/dt)² ]
   - Add weight decay: + 10⁻⁴ × Σ ||W||² over all weight matrices
   This depends on Step 4 (the model) and Step 3 (the data format).

6. **Train the model.** Use Adam optimizer with lr = 10⁻³, full batch (all training points in one batch), for exactly 2000 gradient steps. Apply weight decay 10⁻⁴. Repeat for multiple random seeds (≥ 5). This depends on Steps 3–5. Without full-batch training the loss scale will differ.

7. **Compute the final train loss.** After 2000 steps, evaluate the HNN loss (Equation 3, WITHOUT weight decay term) on the entire training set. This gives a single scalar L_train. Multiply by 10³. Average over all seeds. This depends on Step 6.

8. **Write out `candidate_result`.** The single scalar to report is: **the mean over seeds of (L_HNN_train × 10³), where L_HNN_train is the mean-squared-error of the symplectic gradient prediction on the training partition of the real pendulum dataset, computed as (1/N_train) Σ [(∂H/∂p − dq/dt)² + (∂H/∂q + dp/dt)²] after 2000 full-batch Adam steps with lr=10⁻³ and weight decay 10⁻⁴.** This is the value that, in Table 1, appears as "9.2 ± .5" in the HNN Train Loss column for Task 3 (Real pendulum), where all values are ×10³.

## Assumptions

- **Dataset source and format**: The paper references Schmidt & Lipson (2009) but does not include the data inline. We assume the data is obtainable from the HNN GitHub repo or the original Science supplementary materials, and consists of a single ordered trajectory of (q, p) scalar pairs.
- **Finite-difference scheme**: The paper says "we calculated finite difference approximations" but does not specify central vs. forward differences or the time spacing. We assume central differences for interior points and forward/backward for endpoints, with the time spacing given by the dataset's time column.
- **Number of random seeds**: Table 1 reports mean ± std but does not state how many seeds. We assume at least 5 seeds (the ± .5 uncertainty suggests roughly 5–10 runs).
- **Weight decay inclusion in reported loss**: The paper states weight decay 10⁻⁴ was used during training. We assume the reported "train loss" in Table 1 is the pure HNN loss (Equation 3) without the weight-decay term, as is standard practice.
- **Loss is mean (not sum)**: The paper writes the loss as a norm squared but does not explicitly say whether it is averaged over the batch. Since batch size = full dataset, we assume the loss is the mean over all training points (standard in PyTorch's MSELoss with reduction='mean').
- **Training schedule**: The paper states Adam for 2000 steps. We add an optional L-BFGS polish as a safeguard for convergence, but expect the 2000 Adam steps to be sufficient given the small dataset.
- **Network depth interpretation**: "three layers, 200 hidden units" is interpreted as three hidden layers of 200 units each (plus input and output layers), consistent with the architecture diagram in Figure A.1.