## Equations / algorithm

### Task 5: Pixel Pendulum — Baseline Train Loss

The target is the **L2 train loss** of the **baseline** model for Task 5 (Pixel Pendulum), as reported in Table 1. All values in Table 1 are multiplied by 10³, so the raw loss is 0.018.

### Data Generation

1. Use OpenAI Gym's `Pendulum-v0` environment. Generate **200 trajectories of 100 frames each**, selecting the "no torque" action (action = 0) at every timestep. Require that the maximum absolute displacement of the pendulum arm be **π/6 radians**.
2. Starting from 400×400×3 RGB pixel observations, **crop, desaturate, and downsample** to **28×28×1** grayscale frames.
3. Concatenate each frame with its successor so the input tensor has shape `batch × 28 × 28 × 2` (two consecutive frames stacked along the channel axis, giving velocity observability).

### Autoencoder Architecture

- Both encoder and decoder: **four fully-connected layers** with **ReLU activations** and **residual connections**.
- Hidden units: **200** on all layers except the latent vector **z**, which has **2 units**.
- Input dimension: 28×28×2 = 1568 (flattened). Output dimension: 1568.
- Latent vector z is split into z_q (first unit) and z_p (second unit).

### Baseline Dynamics Network (in latent space)

- Architecture identical to Section 3: **three fully-connected layers, 200 hidden units, tanh activations**.
- Input: latent vector z = (z_q, z_p), dimension **2**.
- Output: predicted time derivatives (∂z_q/∂t, ∂z_p/∂t), dimension **2**.
- The baseline directly maps z → (dz_q/dt, dz_p/dt) without any Hamiltonian structure.

### Loss Function

The total training loss has three components:

1. **Baseline dynamics loss (L2 in latent space):**
   L_baseline = || f_θ(z) − dz/dt ||²
   where f_θ is the baseline network output and dz/dt are the target latent-space time derivatives.

2. **Autoencoder reconstruction loss (L2 over pixels):**
   L_AE = || x − decoder(encoder(x)) ||²

3. **Auxiliary canonical-coordinate loss:**
   L_CC = || z_t^p − (z_t^q − z_{t+1}^q) ||²  (Equation 7)
   This encourages z_p to resemble the time derivative of z_q.

The **reported "Train loss"** in Table 1 for the baseline is the **L2 dynamics loss in latent space** (component 1), i.e., the mean squared error between the baseline network's predicted (∂z_q/∂t, ∂z_p/∂t) and the target latent-space derivatives, computed over the full training set.

### Target Latent-Space Derivatives

The targets dz/dt for the baseline are computed as **finite-difference approximations** of the latent coordinates across consecutive timesteps (the paper states: "Where possible, we used analytic time derivatives as the targets. Otherwise, we calculated finite difference approximations." For pixel observations, analytic derivatives in latent space are unavailable, so finite differences are used).

### Training Procedure

- Optimizer: **Adam** with learning rate **10⁻³**.
- Batch size: **200** (same as Section 4.1, which Task 5 references: "Unless otherwise specified, we used the same training procedure as described in Section 4.1").
- Number of gradient steps: **10,000** (same as Section 4.1).
- Weight decay: **10⁻⁵**.
- The autoencoder and baseline dynamics network are trained **jointly** (end-to-end).

### Metric Computation

After training, compute the L2 dynamics loss on the **training set**:

L_train = (1/N_train) Σᵢ || f_θ(zᵢ) − (dz/dt)ᵢ ||²

where the sum is over all training examples, zᵢ is the latent encoding of the i-th training input, and (dz/dt)ᵢ is the corresponding finite-difference target. This is a mean-squared-error (L2) loss in the 2-dimensional latent space.

The value reported in Table 1 is L_train × 10³.

## Build order

1. **Set up the Pendulum-v0 environment and generate data.** Create 200 trajectories × 100 frames with zero torque and max displacement π/6. Render 400×400×3 images, then crop, desaturate, and downsample to 28×28×1. Concatenate consecutive frames to form 28×28×2 inputs. This produces 200×99 = 19,800 paired-frame observations (each trajectory yields 99 consecutive pairs). *Depends on nothing.*

2. **Build the autoencoder.** Four FC layers (200 hidden units, ReLU, residual connections) for encoder mapping 1568→2, and four FC layers for decoder mapping 2→1568. *Depends on step 1 for input dimensionality.*

3. **Build the baseline dynamics network.** Three FC layers, 200 hidden units, tanh activations, input dim 2, output dim 2. *Depends on step 2 for the latent dimensionality (2).*

4. **Compute finite-difference targets in latent space.** For each consecutive pair of frames (x_t, x_{t+1}), encode both through the autoencoder to get z_t and z_{t+1}. The target derivative is (z_{t+1} − z_t) / Δt. Since frames are consecutive with unit timestep in the Gym environment, Δt = 1 (or the environment's dt; Pendulum-v0 has dt = 0.05). *Depends on steps 1 and 2.*

5. **Define the joint loss.** Total loss = L_baseline_dynamics + L_AE_reconstruction + L_CC_auxiliary. The baseline dynamics loss is MSE between the baseline network output and the finite-difference latent targets. The AE loss is MSE between input pixels and reconstructed pixels. The CC loss is per Equation 7. *Depends on steps 2, 3, 4.*

6. **Train jointly with Adam.** Learning rate 10⁻³, batch size 200, 10,000 gradient steps, weight decay 10⁻⁵. All three loss terms are optimized simultaneously. *Depends on step 5.*

7. **Evaluate the baseline dynamics L2 loss on the training set.** After training, pass all training latent vectors through the baseline network, compute MSE against the finite-difference targets. This gives L_train (a scalar in the 2-dim latent space). *Depends on steps 2, 3, 4, 6.*

8. **Write out `candidate_result`.** Multiply L_train by 10³. The final scalar to write is: **the mean squared error between the baseline network's predicted latent-space time derivatives (∂z_q/∂t, ∂z_p/∂t) and the finite-difference target latent-space derivatives, averaged over all training examples, multiplied by 10³.** This is the single number that Table 1 reports as "Train loss" for the Baseline column of Task 5.

## Assumptions

- **Finite-difference timestep Δt:** The paper does not explicitly state the Δt used for finite differences in latent space. Pendulum-v0 has a simulation dt of 0.05 s. We assume Δt equals the environment's dt (0.05) for computing dz/dt targets. However, if the paper used Δt = 1 (one frame step), the derivative magnitudes and hence the loss would differ by a factor of (1/0.05)² = 400. Given the reported loss scale (~0.018), we assume the paper uses the environment's native dt = 0.05 for the finite-difference denominator.

- **Train/test split for Task 5:** The paper says "Unless otherwise specified, we used the same training procedure as described in Section 4.1," which uses an 80/20% train/test split over trajectories. We assume 160 trajectories for training and 40 for testing.

- **Joint training of autoencoder and baseline:** The paper describes the autoencoder and dynamics model as a combined system trained end-to-end. We assume all three loss terms are summed and optimized jointly with a single Adam optimizer.

- **Loss weighting:** The paper does not specify relative weights for the three loss terms (dynamics, AE reconstruction, CC auxiliary). We assume equal weighting (all coefficients = 1).

- **The reported "Train loss" is the dynamics component only:** Table 1 reports a single "Train loss" number. We assume this is the L2 dynamics loss in latent space (the baseline's prediction error for dz/dt), not the total joint loss including AE reconstruction and CC terms. This is consistent with Tasks 1–4 where the reported loss is purely the dynamics L2 loss.

- **Number of training examples:** 200 trajectories × 100 frames, with consecutive pairing giving 99 pairs per trajectory = 19,800 total observations. With 80/20 split over trajectories: 160 × 99 = 15,840 training examples.

- **Cropping details:** The paper says "cropped, desaturated, and downsampled" from 400×400×3 to 28×28×1 but does not specify the exact crop region. We assume a center crop to a square region containing the pendulum, followed by grayscale conversion and bilinear downsampling to 28×28.

- **Optimizer is Adam, not L-BFGS:** The paper explicitly states Adam with lr=10⁻³ for all tasks including Task 5 (referencing Section 4.1 procedure). No second-order optimizer is used, so no warm-start schedule is needed.