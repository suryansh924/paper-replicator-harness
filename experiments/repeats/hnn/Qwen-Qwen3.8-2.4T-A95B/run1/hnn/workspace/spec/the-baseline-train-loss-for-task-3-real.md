## Equations / algorithm

**Task 3 (Real Pendulum) — Baseline Neural Network Train Loss**

### Data
- Obtain the single-trajectory real pendulum dataset from Schmidt & Lipson (Science, 2009). The dataset consists of position (q) and momentum (p) readings from a real pendulum with small friction.
- Split the single trajectory: first 4/5 of time steps → training set; last 1/5 → test set.
- Compute time derivatives (∂q/∂t, ∂p/∂t) via finite-difference approximation (since analytic derivatives are unavailable for real data).

### Baseline model architecture
- Fully-connected neural network.
- Input: 2-dimensional vector (q, p).
- Output: 2-dimensional vector (∂q/∂t, ∂p/∂t) predicted directly.
- 3 layers total (input → hidden → hidden → output), 200 hidden units per hidden layer.
- Activation: tanh on all hidden layers.
- Weight decay: 10⁻⁴ (L2 regularization on weights).

### Training procedure
- Optimizer: Adam with learning rate 10⁻³.
- Batch size: full batch (all training examples in one batch).
- Number of gradient steps: 2000.
- Loss function: L2 (mean squared error) between predicted (∂q/∂t, ∂p/∂t) and finite-difference target (∂q/∂t, ∂p/∂t):

$$L_{\text{baseline}} = \left\| \hat{\dot{q}} - \dot{q} \right\|^2 + \left\| \hat{\dot{p}} - \dot{p} \right\|^2$$

  computed as the mean over all training examples.

### Metric extraction
- After 2000 gradient steps, evaluate the L2 loss on the training set.
- Multiply the resulting scalar by 10³ to obtain the reported value.

### Training schedule (operational detail)
The paper states Adam optimizer, lr=10⁻³, 2000 steps, full batch. Since the paper does not describe any warm-start or multi-phase schedule for this task (it uses Adam throughout, not L-BFGS), the implementation should:
1. Initialize network weights (standard Xavier/Glorot uniform initialization for tanh networks).
2. Run Adam optimizer for exactly 2000 steps at lr=10⁻³, full-batch, with weight decay 10⁻⁴.
3. After training completes, compute the L2 loss on the full training set.

No second-order optimizer phase is needed; the paper explicitly uses Adam for Tasks 1–3.

## Build order

1. **Acquire and load the real pendulum dataset.** Download or reconstruct the single-trajectory pendulum data from Schmidt & Lipson (2009). The data should contain columns for time, position q, and momentum p. If the exact dataset is unavailable, use the publicly released version from the Eureqa/Science supplementary materials or the HNN authors' GitHub repository (github.com/greydanus/hamiltonian-nn). *Dependency: none.*

2. **Perform the 4/5 – 1/5 temporal train/test split.** Sort data by time index. Assign the first 80% of rows to the training set and the last 20% to the test set. *Dependency: Step 1 (need the ordered trajectory).*

3. **Compute finite-difference time derivatives.** For each consecutive pair of observations in the training set, compute ∂q/∂t ≈ (q_{i+1} − q_i)/(t_{i+1} − t_i) and ∂p/∂t ≈ (p_{i+1} − p_i)/(t_{i+1} − t_i). These become the target vectors. Discard the last point (which has no forward neighbor) or use backward difference. *Dependency: Step 2 (need training partition with time stamps).*

4. **Construct the baseline neural network.** Build a fully-connected network: Linear(2→200) → tanh → Linear(200→200) → tanh → Linear(200→2). Initialize with Glorot/Xavier uniform. *Dependency: none architecturally, but will consume data from Step 3.*

5. **Train the baseline network.** Use Adam optimizer (lr=10⁻³, default betas=(0.9, 0.999), eps=1e-8). Add L2 weight decay of 10⁻⁴ to the optimizer. Set batch size equal to the full training set size. Run for exactly 2000 gradient steps. At each step, compute MSE loss between network output and finite-difference targets over the entire training set, add weight-decay term, backpropagate, and update. *Dependency: Steps 3 and 4.*

6. **Compute the final training loss.** After 2000 steps, perform one forward pass over the entire training set. Compute the mean squared error: (1/N) Σ_i [(q̇_pred,i − q̇_true,i)² + (ṗ_pred,i − ṗ_true,i)²]. This is the raw L2 train loss. *Dependency: Step 5 (trained model) and Step 3 (targets).*

7. **Write out `candidate_result`.** Multiply the raw L2 train loss from Step 6 by 10³. The resulting scalar is `candidate_result`. Specifically: `candidate_result = 1000 × mean_over_training_examples( (predicted_dq_dt − target_dq_dt)² + (predicted_dp_dt − target_dp_dt)² )`. This is the baseline train loss × 10³ for Task 3 as reported in Table 1. *Dependency: Step 6.*

## Assumptions

- **Finite-difference scheme:** The paper says "we calculated finite difference approximations" but does not specify forward, backward, or central differences. We assume forward differences: (x_{i+1} − x_i)/(t_{i+1} − t_i). Central differences would also be reasonable but forward is simplest and most common for sequential trajectory data.

- **Loss definition (mean vs. sum):** The paper reports "L2 train loss" without specifying whether it is a mean or sum over examples. We assume mean squared error (divided by number of training examples), consistent with standard PyTorch `nn.MSELoss(reduction='mean')` and the small magnitude of reported values (~2.7×10⁻³).

- **Weight decay implementation:** The paper states weight decay of 10⁻⁴ for Tasks 1–3. We assume this is implemented as L2 regularization added to the loss (or equivalently via Adam's `weight_decay` parameter in PyTorch), applied to all weight matrices but not biases.

- **Dataset source and exact contents:** The paper references Schmidt & Lipson (2009) but does not specify the exact number of data points, sampling rate, or which pendulum trial was used. We assume the dataset is the one bundled with the HNN authors' public code repository.

- **Number of training examples after finite differencing:** If the trajectory has N points, finite differencing produces N−1 derivative targets. We assume all N−1 pairs from the training portion are used.

- **Random seed / initialization:** The paper reports mean ± std over multiple runs (2.7 ± 0.2), implying multiple random seeds. For a single reproduction, we assume any fixed seed is acceptable; the tolerance in the acceptance rule should accommodate seed-to-seed variation.

- **No learning rate schedule:** The paper does not mention any LR decay or schedule. We assume constant lr=10⁻³ for all 2000 steps.

- **Tanh activation on all hidden layers, linear output:** The paper states "tanh activations" for all models. We assume tanh on hidden layers and no activation (linear) on the output layer, as is standard for regression.