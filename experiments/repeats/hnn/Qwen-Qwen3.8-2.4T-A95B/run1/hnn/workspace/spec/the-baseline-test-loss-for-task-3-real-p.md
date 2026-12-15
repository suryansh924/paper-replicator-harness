## Equations / algorithm

**Task 3 (Real Pendulum) — Baseline Neural Network Test Loss**

### Data
- Obtain the single-trajectory real pendulum dataset from Schmidt & Lipson (Science, 2009). Each observation is a pair (q, p) representing angular position and angular momentum of a real pendulum with small friction.
- Split the single trajectory temporally: the first 4/5 of time steps form the training set; the last 1/5 form the test set.
- Compute time derivatives (∂q/∂t, ∂p/∂t) for each observation using finite-difference approximations (analytic derivatives are not available for real data).

### Baseline model architecture
- Fully-connected neural network.
- Input: 2-dimensional vector (q, p).
- Output: 2-dimensional vector (∂q/∂t, ∂p/∂t) predicted directly.
- 3 layers total (input → hidden → hidden → output), 200 hidden units per hidden layer.
- Activation: tanh on all hidden layers.
- Weight decay: 10⁻⁴ (L2 regularization on weights).

### Training
- Optimizer: Adam with learning rate 10⁻³.
- Batch size: full batch (all training examples in one batch).
- Number of gradient steps: 2000.
- Loss function: L2 (mean squared error) between predicted (∂q/∂t, ∂p/∂t) and finite-difference target (∂q/∂t, ∂p/∂t), plus weight-decay term 10⁻⁴ × Σ‖W‖².

### Evaluation
- After training, compute the L2 test loss on the held-out last 1/5 of the trajectory:

$$L_{\text{test}} = \frac{1}{N_{\text{test}}} \sum_{i=1}^{N_{\text{test}}} \left\| \hat{S}_\theta(q_i, p_i) - S_i \right\|^2$$

where $\hat{S}_\theta$ is the baseline network output, $S_i = (\partial q/\partial t, \partial p/\partial t)_i$ is the finite-difference target, and $N_{\text{test}}$ is the number of test observations.

- The reported quantity in Table 1 is this test loss multiplied by 10³.

### Multiple runs
- The paper reports mean ± standard deviation, implying multiple random seeds. Run the training procedure for several seeds (e.g., 5–10) and report the mean of (test_loss × 10³).

## Build order

1. **Acquire and load the real pendulum dataset.** Download or reconstruct the single-trajectory pendulum data from Schmidt & Lipson (2009). The data consists of time-stamped (q, p) pairs. Verify the trajectory length and that q represents angular position, p represents angular momentum. Without this step, no derivatives or splits can be computed.

2. **Compute finite-difference time derivatives.** For each interior point in the trajectory, approximate ∂q/∂t and ∂p/∂t using central finite differences: (x_{i+1} − x_{i−1}) / (t_{i+1} − t_{i−1}). Endpoints use forward/backward differences or are discarded. This produces the target vectors S_i. Skipping this means the network has no supervision signal.

3. **Perform the 4/5 – 1/5 temporal train/test split.** Assign the first 80% of trajectory points (and their derivatives) to the training set and the last 20% to the test set. This split is critical because the test distribution differs slightly from training (energy decays due to friction). Without this split, the test loss cannot be computed on held-out data.

4. **Implement the baseline neural network.** Build a fully-connected network: Linear(2→200) → tanh → Linear(200→200) → tanh → Linear(200→2). No special output activation. Initialize with default PyTorch/JAX initialization. This depends on knowing the input/output dimensionality from steps 1–2.

5. **Implement the training loop.** Use Adam optimizer with lr=10⁻³, full-batch training for exactly 2000 gradient steps. The loss at each step is MSE between network output and finite-difference targets over the training set, plus L2 weight decay with coefficient 10⁻⁴. This depends on the model (step 4) and the training data (steps 1–3).

6. **Evaluate test loss.** After 2000 training steps, run the trained network on the test set (last 1/5 of trajectory) and compute the mean squared error between predictions and finite-difference targets. This is a single scalar. Multiply by 10³.

7. **Repeat over multiple seeds and average.** Run steps 4–6 for multiple random initializations (e.g., 5 seeds). Compute the mean of (test_loss × 10³) across seeds.

8. **Write out `candidate_result`.** The final scalar to report is: the mean, over random seeds, of the L2 test loss of the baseline neural network on Task 3 (real pendulum), multiplied by 10³. Specifically, this is (1/N_test) × Σ ‖ŷ_i − y_i‖² evaluated on the last 1/5 of the Schmidt & Lipson pendulum trajectory, where ŷ_i is the 2D output of the trained baseline network and y_i is the finite-difference derivative target, then scaled by 1000. This is the value in the "Baseline / Test loss" column for "Task 3: Real pendulum" in Table 1.

## Assumptions

- **Dataset source and format:** The paper references Schmidt & Lipson (2009) but does not specify the exact file, number of time steps, or time spacing. We assume the dataset is the one publicly available from the Eureqa/Science paper supplementary materials or the HNN GitHub repository (github.com/greydanus/hamiltonian-nn), consisting of a single pendulum trajectory with uniform time spacing.

- **Finite-difference scheme:** The paper says "we calculated finite difference approximations" without specifying the stencil. We assume central differences for interior points: (x_{i+1} − x_{i−1})/(t_{i+1} − t_{i−1}).

- **Number of random seeds:** The paper reports ± standard deviations but does not state how many runs were performed. We assume 5 independent runs with different random seeds.

- **Weight decay application:** The paper states weight decay of 10⁻⁴ for the first three tasks. We assume this is standard L2 regularization added to the loss (not decoupled weight decay / AdamW).

- **Loss definition (MSE vs sum):** The paper says "L2 test loss." We assume this is mean squared error (averaged over test points and over the 2 output dimensions), consistent with standard PyTorch `nn.MSELoss(reduction='mean')`.

- **Network depth interpretation:** "Three layers, 200 hidden units" is interpreted as 3 weight layers (input→200→200→output), i.e., 2 hidden layers of width 200.

- **No explicit train/test split ratio ambiguity:** The paper clearly states first 4/5 for training, last 1/5 for testing. We take this literally.

- **Training is not L-BFGS / second-order:** The paper explicitly states Adam optimizer for Tasks 1–3, so no second-order warm-start schedule is needed. Training is purely first-order Adam for 2000 steps.