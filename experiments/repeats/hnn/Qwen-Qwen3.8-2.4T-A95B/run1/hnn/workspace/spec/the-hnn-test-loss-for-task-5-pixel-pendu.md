## Equations / algorithm

### Task 5: Pixel Pendulum — HNN Test Loss

The target is the L2 test loss of the Hamiltonian Neural Network (HNN) component of the Pixel Pendulum model, evaluated on held-out test trajectories. All values in Table 1 are multiplied by 10³.

### Data Generation

1. Use OpenAI Gym's `Pendulum-v0` environment. At every timestep, choose the "no torque" action (action = 0).
2. Generate 200 trajectories of 100 frames each.
3. Require that the maximum absolute displacement of the pendulum arm be π/6 radians. (Initialize/reset the environment so that |θ| ≤ π/6 for all frames in a trajectory; discard or re-sample trajectories that violate this.)
4. Observations are 400×400×3 RGB pixel images. Crop, desaturate (convert to grayscale), and downsample each frame to 28×28×1.
5. Concatenate each frame with its successor to form input tensors of shape (batch, 28, 28, 2). This yields 99 input pairs per trajectory.

### Model Architecture

**Autoencoder:**
- Encoder: 4 fully-connected layers with ReLU activations and residual connections. Hidden width = 200 on all layers except the latent vector z, which has 2 units.
- Decoder: 4 fully-connected layers with ReLU activations and residual connections. Hidden width = 200. Output dimension = 28×28×1 = 784.
- Input to encoder: flattened 28×28×2 = 1568-dimensional vector.

**HNN component (operates in latent space z ∈ ℝ²):**
- 3 fully-connected layers, 200 hidden units per layer, tanh activations.
- Input: z = (z_q, z_p) ∈ ℝ². Output: scalar H_θ(z).
- The HNN predicts dynamics via the symplectic gradient:
  - dz_q/dt = ∂H_θ/∂z_p
  - dz_p/dt = −∂H_θ/∂z_q

**Baseline NN (for comparison, same latent space):**
- 3 fully-connected layers, 200 hidden units, tanh activations.
- Input: z ∈ ℝ². Output: (dz_q/dt, dz_p/dt) directly.

### Loss Function

The total loss for the HNN model is:

L_total = L_HNN + L_AE + λ_CC · L_CC + λ_wd · ||W||²

where:

- **HNN loss** (Equation 3, applied in latent space):
  L_HNN = ||∂H_θ/∂z_p − dz_q/dt||² + ||∂H_θ/∂z_q + dz_p/dt||²
  
  The targets dz_q/dt and dz_p/dt are finite-difference approximations of the time derivatives of the latent coordinates (since analytic derivatives are not available in pixel/latent space).

- **Autoencoder loss** (L2 reconstruction over pixels):
  L_AE = ||x − decode(encode(x))||²

- **Canonical coordinates auxiliary loss** (Equation 7):
  L_CC = ||z_t^p − (z_t^q − z_{t+1}^q)||²
  
  This encourages the second half of z (z_p) to resemble the time derivative of the first half (z_q).

- **Weight decay**: λ_wd = 10⁻⁵ applied to all model weights.

### Training Procedure

- Optimizer: Adam with learning rate 10⁻³.
- Batch size: 200 (same as Section 4.1 procedure).
- Number of gradient steps: 10,000 (same as Section 4.1: "Unless otherwise specified, we used the same training procedure as described in Section 4.1").
- Train/test split: 80/20% split over trajectories (160 train, 40 test).
- Full-batch within each mini-batch of 200 trajectories' worth of data points.

### Evaluation (Test Loss)

After training, compute the HNN test loss on the held-out 20% of trajectories:

L_test = (1/N_test) Σᵢ [ ||∂H_θ/∂z_p − dz_q/dt||² + ||∂H_θ/∂z_q + dz_p/dt||² ]

where the sum is over all test data points, and the time derivatives are finite-difference approximations computed from consecutive latent frames.

The reported value in Table 1 is L_test × 10³.

### Training Schedule (Operational)

Since the paper uses Adam (a first-order optimizer) for all 10,000 steps and does not employ L-BFGS or any second-order method for this task, no warm-start/second-order schedule is needed. Train with Adam for exactly 10,000 steps at lr=10⁻³.

## Build order

1. **Set up the Pendulum-v0 environment and generate raw data.** Install OpenAI Gym, create the Pendulum-v0 environment. Write a loop that resets the environment with initial angle |θ| ≤ π/6, steps with action=0 for 100 frames, and records the 400×400×3 RGB observation at each step. Collect 200 such trajectories. If this step is skipped, there is no pixel data to process.

2. **Preprocess frames to 28×28×1 and form consecutive pairs.** For each 400×400×3 frame: crop to the relevant pendulum region, convert to grayscale (desaturate), resize/downsample to 28×28×1. Then for each trajectory, concatenate frame t with frame t+1 to form a (28, 28, 2) input. This produces 99 samples per trajectory, 19,800 total. Depends on step 1 for raw frames.

3. **Compute finite-difference time-derivative targets in latent space (placeholder) or pixel space.** Since the autoencoder is not yet trained, store the consecutive-frame pairs. The finite-difference targets dz/dt will be computed after the autoencoder maps frames to latent vectors: dz_q/dt ≈ z_q(t+1) − z_q(t), dz_p/dt ≈ z_p(t+1) − z_p(t). Depends on step 2 for the frame pairs.

4. **Implement the autoencoder (encoder + decoder).** Build 4-layer FC encoder (input 1568 → 200 → 200 → 200 → 2) with ReLU and residual connections, and 4-layer FC decoder (2 → 200 → 200 → 200 → 784) with ReLU and residual connections. Depends on step 2 for input dimensionality.

5. **Implement the HNN module.** Build a 3-layer FC network (input 2 → 200 → 200 → 1) with tanh activations. Implement the symplectic gradient via autograd: compute ∂H/∂z_p and ∂H/∂z_q using torch.autograd.grad or equivalent. Depends on step 4 for the latent space.

6. **Implement the combined loss function.** Code L_HNN (Equation 3 in latent space), L_AE (pixel reconstruction L2), L_CC (Equation 7), and weight decay (10⁻⁵). Depends on steps 3, 4, 5.

7. **Perform the 80/20 train/test split over trajectories.** Randomly assign 160 trajectories to train and 40 to test. Depends on steps 1–2 for the full dataset.

8. **Train the model with Adam.** Use Adam optimizer, lr=10⁻³, batch_size=200 (over trajectory-sample pairs), for 10,000 gradient steps. Train end-to-end (autoencoder + HNN jointly). Depends on steps 4–7.

9. **Evaluate HNN test loss.** After training, pass all test-set consecutive-frame pairs through the encoder to get latent vectors. Compute finite-difference targets dz/dt from consecutive latent frames. Evaluate L_HNN (Equation 3) averaged over all test points. Multiply the result by 10³. Depends on step 8 for trained weights and step 7 for the test split.

10. **Write out `candidate_result`.** The single scalar to output is: the mean L2 HNN loss on the test set (averaged over all test data points), where the loss per point is ||∂H_θ/∂z_p − dz_q/dt||² + ||∂H_θ/∂z_q + dz_p/dt||², multiplied by 10³. This is the HNN test loss × 10³ for Task 5 (Pixel pendulum) as reported in Table 1.

## Assumptions

- **Finite-difference time step**: The paper does not state the simulation dt for Pendulum-v0. We assume the default OpenAI Gym Pendulum-v0 timestep of dt = 0.05 s, and that finite differences are computed as (z(t+1) − z(t)) / dt or simply z(t+1) − z(t) depending on whether the loss normalizes by dt. Given the loss magnitudes reported (~0.018), we assume the derivative is computed as (z(t+1) − z(t)) without dividing by dt (i.e., per-frame difference).

- **Cropping procedure**: The paper says frames are "cropped" from 400×400×3 but does not specify the crop region. We assume a center crop to remove borders, followed by grayscale conversion and resize to 28×28.

- **Train/test split randomness**: The 80/20 split over trajectories is assumed to be random. The reported value includes ±0.3 uncertainty (×10⁻³), suggesting multiple seeds or runs were averaged.

- **Batch size interpretation**: "Batch size of 200" from Section 4.1 is assumed to mean 200 sample pairs per gradient step (not 200 full trajectories).

- **Number of training steps**: The paper says "same training procedure as described in Section 4.1" which specifies 10,000 gradient steps. We use 10,000 steps.

- **Loss averaging**: The test loss is assumed to be the mean (not sum) over all test data points.

- **Weight decay application**: Weight decay of 10⁻⁵ is applied to all parameters (autoencoder + HNN) via L2 regularization added to the loss, or equivalently via Adam's weight_decay argument.