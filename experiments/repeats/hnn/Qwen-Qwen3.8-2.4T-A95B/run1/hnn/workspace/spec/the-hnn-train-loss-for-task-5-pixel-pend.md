## Equations / algorithm

### Data generation (Task 5: Pixel Pendulum)

1. Use OpenAI Gym's `Pendulum-v0` environment. Generate **200 trajectories of 100 frames each**, selecting the "no torque" action (action = 0) at every timestep. Require that the maximum absolute angular displacement of the pendulum arm is **π/6 radians** (reject/re-sample trajectories that exceed this).
2. Each frame is originally 400×400×3 RGB. Crop, desaturate (convert to grayscale), and downsample to **28×28×1**. Concatenate each frame with its successor so each input sample is a tensor of shape **(28, 28, 2)**.
3. Perform an **80/20% train/test split over trajectories** (160 train, 40 test), following the procedure stated for Task 4 which Task 5 says it reuses ("Unless otherwise specified, we used the same training procedure as described in Section 4.1").

### Model architecture

**Autoencoder (encoder + decoder):**
- Fully-connected layers only (no convolutions).
- Four FC layers each for encoder and decoder, with **ReLU activations** and **residual (skip) connections**.
- **200 hidden units** on all layers except the latent vector **z**, which has **2 units**.
- Input dimension: 28×28×2 = 1568. Output dimension of decoder: 28×28×1 = 784.

**HNN component (operates on the 2-dim latent z):**
- Three fully-connected layers, **200 hidden units**, **tanh activations** (same architecture as Section 3).
- Input: z = (z_q, z_p) ∈ ℝ². Output: scalar H_θ(z).
- The HNN predicts dynamics via the symplectic gradient:

$$\dot{z}_q = \frac{\partial H_\theta}{\partial z_p}, \quad \dot{z}_p = -\frac{\partial H_\theta}{\partial z_q}$$

**Baseline NN (for comparison, same latent space):**
- Three FC layers, 200 hidden units, tanh activations.
- Input: z ∈ ℝ². Output: (∂z_q/∂t, ∂z_p/∂t) directly.

### Loss function

The total loss has three terms:

$$\mathcal{L} = \mathcal{L}_{\text{HNN}} + \mathcal{L}_{\text{AE}} + \mathcal{L}_{\text{CC}}$$

1. **HNN loss** (Equation 3, applied in latent space):
$$\mathcal{L}_{\text{HNN}} = \left\|\frac{\partial H_\theta}{\partial z_p} - \frac{\partial z_q}{\partial t}\right\|^2 + \left\|\frac{\partial H_\theta}{\partial z_q} + \frac{\partial z_p}{\partial t}\right\|^2$$
Time derivatives ∂z/∂t are computed via finite differences from consecutive latent codes.

2. **Autoencoder loss**: L2 (MSE) reconstruction loss over pixels.

3. **Canonical-coordinate auxiliary loss** (Equation 7):
$$\mathcal{L}_{\text{CC}} = \left\| z_t^p - (z_t^q - z_{t+1}^q) \right\|^2$$
This encourages the second half of z (z_p) to resemble the time-derivative of the first half (z_q).

### Training procedure

- **Optimizer**: Adam, learning rate **10⁻³**.
- **Batch size**: 200 (following Section 4.1 procedure).
- **Training steps**: **10,000 gradient steps** (following Section 4.1 procedure).
- **Weight decay**: **10⁻⁵** (L2 regularization on all weights).
- Full-batch within each mini-batch of 200 samples.

Since the paper uses Adam as the sole optimizer for this task (not L-BFGS), no second-order warm-start schedule is needed. Train for the full 10,000 Adam steps.

### Metric extraction

After training, compute the **L2 train loss** of the HNN model. The paper reports this value multiplied by 10³. Specifically:

- The "train loss" reported in Table 1 is the L2 loss (Equation 3 form) evaluated on the training set after convergence.
- The reported number in Table 1 for Task 5 HNN Train loss is the value ×10³.

## Build order

1. **Set up the Gym environment and generate data.** Install OpenAI Gym, use `Pendulum-v0`. Generate 200 trajectories × 100 frames with zero torque, enforcing max |θ| ≤ π/6. Render each frame as 400×400×3 RGB. *Depends on nothing.* If skipped, no data exists for any subsequent step.

2. **Preprocess frames.** Crop, desaturate (grayscale), and downsample each 400×400×3 frame to 28×28×1. Concatenate consecutive frames to form 28×28×2 inputs. *Depends on step 1.* If skipped, the autoencoder input shape is wrong.

3. **Split data.** Perform 80/20 train/test split over trajectories (160 train, 40 test). *Depends on step 2.* If skipped, no evaluation protocol exists.

4. **Build the autoencoder.** Implement encoder (4 FC layers, 200 units, ReLU, residual connections, input 1568 → latent 2) and decoder (4 FC layers, 200 units, ReLU, residual connections, latent 2 → output 784). *Depends on step 2 for input/output dimensions.* If skipped, no latent representation exists for the HNN.

5. **Build the HNN module.** Implement a 3-layer FC network (200 hidden units, tanh) mapping z ∈ ℝ² → scalar H. Implement symplectic gradient via autograd: ∂H/∂z_p and −∂H/∂z_q. *Depends on step 4 for the latent space.* If skipped, no Hamiltonian dynamics can be computed.

6. **Compute time-derivative targets.** For each pair of consecutive frames in a trajectory, encode both to get z_t and z_{t+1}. Compute finite-difference velocity targets: ∂z/∂t ≈ z_{t+1} − z_t (assuming unit time-step between frames). *Depends on steps 4 and 5.* If skipped, the HNN loss has no target.

7. **Implement the combined loss.** Sum: (a) HNN loss (symplectic-gradient predictions vs. finite-difference targets), (b) autoencoder L2 reconstruction loss on pixels, (c) canonical-coordinate loss L_CC. Add L2 weight decay with coefficient 10⁻⁵. *Depends on steps 4–6.* If skipped, training cannot proceed.

8. **Train the model.** Use Adam optimizer with lr=10⁻³, batch size 200, for 10,000 gradient steps. *Depends on step 7.* If skipped, no learned model exists.

9. **Evaluate and extract the scalar.** After training, compute the HNN component of the L2 loss (Equation 3 evaluated on the full training set, i.e., the mean squared error of the symplectic-gradient predictions vs. the finite-difference velocity targets, averaged over all training samples). Multiply this value by 10³. Write out this single scalar as `candidate_result`. Specifically: `candidate_result` = 10³ × (mean over all training samples of [ (∂H_θ/∂z_p − ∂z_q/∂t)² + (∂H_θ/∂z_q + ∂z_p/∂t)² ]). This is the HNN train loss ×10³ for Task 5.

## Assumptions

- **Train/test split ratio**: The paper says Task 5 uses "the same training procedure as described in Section 4.1," which specifies an 80/20% split over trajectories. We assume this applies to Task 5 as well (160 train / 40 test trajectories).
- **Finite-difference time step**: The paper does not state the dt used for finite differences in latent space. We assume unit time-step (dt = 1 frame), so ∂z/∂t ≈ z_{t+1} − z_t.
- **Loss aggregation**: The paper reports "L2 train loss" without specifying whether it is a sum or mean over samples. We assume it is the **mean** over all training samples (standard practice for reporting MSE-type losses).
- **What "train loss" includes**: Table 1 reports a single "Train loss" column for the HNN. We assume this is the HNN dynamical loss component only (Equation 3 in latent space), not the total combined loss including autoencoder reconstruction and L_CC terms. This is consistent with Tasks 1–4 where only the HNN loss (Equation 3) is reported.
- **Gym rendering and preprocessing details**: The exact crop region and desaturation method are not specified. We assume center-crop to a square region containing the pendulum, standard luminance-weighted grayscale conversion, and bilinear downsampling to 28×28.
- **Number of input frames per sample**: Each model input is two consecutive frames concatenated along the channel dimension (28×28×2), giving 99 usable samples per 100-frame trajectory.
- **Weight decay application**: Weight decay of 10⁻⁵ is applied to all trainable parameters (both autoencoder and HNN) via L2 regularization added to the loss.
- **Random seed / variance**: The paper reports 19 ± 0.2 (×10⁻³), implying multiple runs. A single run should land within this range. No specific seed is mandated.
- **Optimizer is Adam only**: Unlike some physics-informed NN papers that use L-BFGS, this paper explicitly states Adam with lr=10⁻³ for all tasks including Task 5. No second-order optimizer or warm-start schedule is needed.