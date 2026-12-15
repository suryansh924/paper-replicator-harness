## Equations / algorithm

### Task 5: Pixel Pendulum — Baseline Model Test Loss

**Data generation:**
1. Use OpenAI Gym's `Pendulum-v0` environment. At every timestep, apply the "no torque" action (action = 0).
2. Generate 200 trajectories of 100 frames each. Require that the maximum absolute displacement of the pendulum arm be π/6 radians (i.e., initialize/reset the environment so the pendulum never exceeds this angle).
3. Each frame is originally a 400×400×3 RGB image. Crop, desaturate (convert to grayscale), and downsample to 28×28×1.
4. Concatenate each frame with its successor to form input tensors of shape `batch × 28 × 28 × 2` (two consecutive frames so velocity is observable).
5. Perform an 80/20% train/test split over trajectories (160 train, 40 test).

**Baseline model architecture:**
- The baseline is a fully-connected neural network that takes the flattened 28×28×2 = 1568-dimensional input and directly outputs a 2-dimensional vector (∂q/∂t, ∂p/∂t) in the latent space.
- However, since this is the *pixel* pendulum task, the baseline operates in the latent space of a shared autoencoder. The full model is: Autoencoder (encoder + decoder) + Baseline dynamics network.
- **Autoencoder:** Both encoder and decoder are composed of four fully-connected layers with ReLU activations and residual connections. Hidden units: 200 on all layers except the latent vector z, which has 2 units. Input dimension: 1568 (flattened 28×28×2). Output dimension of decoder: 784 (single 28×28×1 frame reconstructed).
- **Baseline dynamics network:** Same architecture as described in Section 3 of the paper: three fully-connected layers, 200 hidden units, tanh activations. Input: 2 (latent z). Output: 2 (time derivatives in latent space).

**Loss function (three terms):**
1. **Baseline dynamics loss:** L2 loss between the baseline network's predicted derivatives and the target derivatives in latent space. Targets are computed via finite differences of the latent codes: (z_{t+1} - z_t) / dt.
2. **Autoencoder reconstruction loss:** L2 loss over pixels between the decoder output and the original frame.
3. **Auxiliary canonical-coordinates loss (Equation 7):**
   L_CC = || z_t^p - (z_t^q - z_{t+1}^q) ||²
   where z^q is the first element of the 2-dim latent vector and z^p is the second. This encourages z^p to resemble the time derivative of z^q.

**Training procedure:**
- Optimizer: Adam with learning rate 10⁻³.
- Batch size: 200 (as stated for Task 4, and Task 5 says "same training procedure as described in Section 4.1").
- Number of gradient steps: 10,000 (same as Task 4).
- Weight decay: 10⁻⁵.
- Full-batch is NOT used here; batch size is 200.

**Evaluation (test loss):**
- After training, compute the L2 test loss on the held-out 20% of trajectories.
- The test loss reported in Table 1 is the L2 loss on the dynamics component (baseline predicting derivatives in latent space), evaluated on test data.
- All values in Table 1 are multiplied by 10³.

**The reported quantity:** The baseline test loss for Task 5, multiplied by 10³.

## Build order

1. **Set up the Pendulum-v0 environment and generate data.** Install OpenAI Gym. Write a data-collection loop that resets the pendulum with initial angle constrained to |θ| ≤ π/6, applies zero torque at every step, and records 200 trajectories × 100 frames of 400×400×3 RGB images. *Depends on nothing prior.* If skipped, no data exists for any subsequent step.

2. **Preprocess frames.** For each 400×400×3 image: crop to the pendulum region (center crop to square region containing the arm), desaturate to grayscale, downsample to 28×28×1. Then concatenate consecutive frames to produce 28×28×2 tensors. *Depends on step 1.* Without this, the autoencoder input shape is wrong.

3. **Split into train/test.** Perform an 80/20% split over trajectories: 160 trajectories for training, 40 for testing. *Depends on step 2.* Skipping this means test loss cannot be computed separately.

4. **Build the autoencoder.** Encoder: four FC layers, 200 hidden units each, ReLU activations, residual connections, input dim 1568, output dim 2. Decoder: four FC layers, 200 hidden units each, ReLU activations, residual connections, input dim 2, output dim 784. *Depends on step 2 (input shape).* Without the autoencoder, the baseline dynamics network has no latent space to operate in.

5. **Build the baseline dynamics network.** Three FC layers, 200 hidden units, tanh activations. Input dim: 2 (latent z). Output dim: 2 (predicted dz/dt). *Depends on step 4 (latent dimensionality).*

6. **Define the combined loss.** Sum of: (a) L2 between baseline output and finite-difference targets in latent space, (b) L2 reconstruction loss (decoder output vs. original single frame pixels), (c) auxiliary L_CC loss from Equation 7. *Depends on steps 4 and 5.*

7. **Train the full model.** Use Adam optimizer, lr=10⁻³, weight decay=10⁻⁵, batch size=200, for 10,000 gradient steps. Train the autoencoder and baseline dynamics network jointly (end-to-end). *Depends on steps 3–6.*

8. **Evaluate test loss.** After training, run the model on the 40 held-out test trajectories. Compute the L2 loss between the baseline dynamics network's predictions and the finite-difference targets in latent space on test data. Average over all test examples. *Depends on step 7 (trained weights) and step 3 (test split).*

9. **Write out `candidate_result`.** Multiply the average L2 test loss (from step 8) by 10³. Write this single scalar as `candidate_result`. Specifically: it is 1000 × (mean over all test-set examples of the squared L2 norm of the difference between the baseline network's predicted 2-dim derivative vector and the finite-difference target derivative vector in the autoencoder's latent space). Two engineers must compute the identical quantity: the mean per-example ||predicted_dz/dt − target_dz/dt||² on the test set, scaled by 10³.

## Assumptions

- **Crop operation:** The paper says "cropped" but does not specify the exact crop region. We assume a center crop to the square region containing the pendulum arm (likely 400×400 → some smaller square, or the full frame is kept and only desaturated/downsampled). Given the pendulum is centered in the Gym rendering, a center crop that retains the full pendulum is assumed. If the crop is ambiguous, we assume the full 400×400 frame is simply desaturated and resized to 28×28 (i.e., the "crop" removes no pixels or is trivial).

- **Finite-difference dt:** The paper does not state the timestep dt of the Pendulum-v0 environment explicitly in the text. OpenAI Gym's Pendulum-v0 uses dt = 0.05 s. We assume this default.

- **Training schedule / warm-start:** The paper states Adam optimizer with lr=10⁻³ for 10,000 steps. No L-BFGS or second-order optimizer is mentioned for Task 5. No warm-start procedure is described. We use Adam for all 10,000 steps as stated.

- **Loss reported in Table 1:** The paper says "L2 test loss" is logged. For the pixel pendulum task, we assume this refers to the dynamics loss component (baseline predicting derivatives in latent space), not the autoencoder reconstruction loss or the auxiliary loss. The table caption says "All values are multiplied by 10³."

- **Batch size for Task 5:** The paper says "Unless otherwise specified, we used the same training procedure as described in Section 4.1." Section 4.1 states batch size of 200. We use batch size 200.

- **Number of training steps for Task 5:** Same reference to Section 4.1 gives 10,000 gradient steps.

- **Weight decay:** Explicitly stated as 10⁻⁵ for Task 5.

- **Autoencoder input/output:** The input to the autoencoder is the concatenated 28×28×2 tensor (1568 dims). The decoder reconstructs a single 28×28×1 frame (784 dims). This is inferred from the description that frames are concatenated for velocity observability but reconstruction is of individual frames.

- **Residual connections in autoencoder:** The paper states "residual connections" in the four FC layers. We assume standard skip connections adding the input of a layer (or block of layers) to its output, with appropriate linear projection if dimensions differ. Since all hidden layers are 200 units, residual connections are straightforward additions between same-width layers.

- **Baseline dynamics network architecture for Task 5:** The paper says "we used the same architecture and parameters as described in Section 3" for the HNN component. For the baseline, Section 3 describes: three layers, 200 hidden units, tanh activations. We assume the baseline dynamics network in Task 5 also uses this architecture (3 layers, 200 hidden, tanh), operating in the 2-dim latent space.

- **Random seed / initialization:** Not specified. Results are reported with confidence intervals (17 ± 0.3 × 10⁻³), suggesting multiple runs. We assume a single run with default PyTorch/TensorFlow initialization is sufficient to land within tolerance.