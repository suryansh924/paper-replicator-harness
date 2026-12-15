## Equations / algorithm

### Task 5: Pixel Pendulum — HNN Energy Metric

The energy metric is defined in Section 3.1: integrate the trained model forward from a random test point using RK4 (scipy.integrate.solve_ivp, rtol=atol=1e-9), decode the predicted trajectory to an observable space, and compute MSE between the model's predicted trajectory and the ground-truth trajectory over the integration horizon.

For Task 5 specifically (Section 5.2): integration is performed **in the latent space** of the autoencoder, then the latent trajectory is **projected to pixel space using the decoder**. The ground-truth trajectory is the sequence of pixel observations from the test set. The energy metric is:

$$\text{Energy MSE} = \frac{1}{T \cdot D} \sum_{t=1}^{T} \| \hat{x}_t - x_t \|^2$$

where $\hat{x}_t = \text{Decoder}(\hat{z}_t)$ is the model's predicted pixel observation at time $t$ (obtained by integrating the learned dynamics in latent space from $z_0$ and decoding), $x_t$ is the ground-truth pixel observation, $T$ is the number of integration steps, and $D$ is the pixel dimensionality (28×28×1 = 784).

### Data generation
- Use OpenAI Gym `Pendulum-v0` environment with action = 0 (no torque) at every timestep.
- Generate 200 trajectories of 100 frames each.
- Maximum absolute displacement of pendulum arm: π/6 radians.
- Raw observations: 400×400×3 RGB. Preprocess: crop, desaturate, downsample to 28×28×1.
- Concatenate each frame with its successor → input tensor shape: batch × 28 × 28 × 2.
- 80/20 train/test split over trajectories (160 train, 40 test).

### Model architecture
- **Autoencoder**: Encoder and decoder each have 4 fully-connected layers, relu activations, residual connections, 200 hidden units on all layers except the latent vector z which has 2 units.
- **HNN**: 3 fully-connected layers, 200 hidden units, tanh activations. Input: z (2 units). Output: scalar H_θ(z). Dynamics computed via symplectic gradient: dz_q/dt = ∂H/∂z_p, dz_p/dt = −∂H/∂z_q.
- **Baseline NN**: Same architecture as HNN but directly outputs (dz_q/dt, dz_p/dt) from z.

### Loss function
Three terms:
1. **HNN loss** (Eq. 3): $\|\partial H_\theta/\partial z_p - \dot{z}_q\|^2 + \|\partial H_\theta/\partial z_q + \dot{z}_p\|^2$
2. **Autoencoder loss**: L2 reconstruction loss over pixels.
3. **Canonical coordinates loss** (Eq. 7): $L_{CC} = \|z_t^p - (z_t^q - z_{t+1}^q)\|^2$

### Training procedure
- Optimizer: Adam, learning rate 1e-3.
- Batch size: 200 (same as Section 4.1).
- Training steps: 10,000 gradient steps (same as Section 4.1).
- Weight decay: 1e-5.
- Time derivatives for HNN loss: finite-difference approximations in latent space (since analytic derivatives are not available for pixel data).

### Integration for energy metric
- Integrator: 4th-order Runge-Kutta via `scipy.integrate.solve_ivp` with `method='RK45'` or explicit `RK4`, rtol=1e-9, atol=1e-9.
- Integrate in latent space from a random test point z_0 for the duration of the test trajectory.
- At each timestep, decode $\hat{z}_t$ to pixel space via the decoder network.
- Compare decoded predictions $\hat{x}_t$ against ground-truth pixel frames $x_t$.
- Compute MSE over all timesteps and all pixel dimensions.

### Final metric
The reported value in Table 1 is the energy MSE multiplied by 10³. The HNN energy metric × 10³ for Task 5 is the target.

## Build order

1. **Set up Pendulum-v0 data pipeline**: Install OpenAI Gym, generate 200 trajectories of 100 frames with zero torque and max displacement π/6. Preprocess frames (crop, desaturate, downsample to 28×28×1). Concatenate successive frames to form 28×28×2 inputs. Split 80/20 into train (160 trajectories) and test (40 trajectories). *Depends on nothing; all subsequent steps need this data.*

2. **Build autoencoder**: Implement encoder (4 FC layers, 200 units, relu, residual connections, output 2) and decoder (4 FC layers, 200 units, relu, residual connections, output 784). Verify it can reconstruct input frames with reasonable L2 loss. *Depends on step 1 for training data. Skipping this means no latent space exists for the HNN.*

3. **Build HNN and Baseline models**: HNN: 3 FC layers, 200 hidden units, tanh, input dim 2, output dim 1. Baseline: same architecture but output dim 2. Implement symplectic gradient computation (autograd of HNN output w.r.t. input z). *Depends on step 2 for the latent space dimensionality and the encoding function.*

4. **Implement combined training loop**: Joint loss = HNN loss + autoencoder reconstruction loss + canonical coordinates loss (Eq. 7). Adam optimizer, lr=1e-3, weight decay 1e-5, batch size 200, 10,000 steps. Compute finite-difference time derivatives in latent space for HNN targets. Train end-to-end. *Depends on steps 1–3. Without the autoencoder trained jointly, the latent space won't support meaningful dynamics.*

5. **Implement integration and decoding for evaluation**: From a random test trajectory's initial latent code z_0 = Encoder(x_0), integrate the HNN dynamics (symplectic gradient) in latent space using scipy.integrate.solve_ivp with RK4(5), rtol=atol=1e-9, for the full trajectory duration (100 frames). At each output timestep, decode the latent state to pixel space via the Decoder. Also obtain the ground-truth pixel trajectory from the test set. *Depends on step 4 for trained model weights.*

6. **Compute energy MSE and write candidate_result**: Compute MSE between the decoded predicted pixel trajectory and the ground-truth pixel trajectory over all timesteps and all 784 pixel dimensions. Multiply this MSE by 10³. Write out this single scalar as `candidate_result`: the mean squared error between the HNN model's decoded pixel-space trajectory and the ground-truth pixel-space trajectory, integrated from a random test initial condition over the test trajectory duration, multiplied by 10³.

## Assumptions

- **Integration duration for energy metric**: The paper does not explicitly state how many timesteps to integrate for the energy metric in Task 5. We assume integration over the full 100-frame test trajectory (matching the trajectory length used in data generation).
- **Random test point selection**: The paper says "a random test point" but does not specify which test trajectory or frame. We assume averaging over multiple random test trajectories (or a single representative one) from the 40 test trajectories. The reported value includes ±0.01 uncertainty suggesting averaging over seeds/trajectories.
- **Pixel-space comparison**: The paper says integration is in latent space then "projected to pixel space using the decoder network" for visualization. We assume the energy MSE is computed in the decoded pixel space (28×28×1), not in latent space, consistent with the paper's statement that the metric measures how dynamics "diverged from the ground truth" and the ground truth being pixel observations.
- **Finite-difference time derivatives**: Since analytic derivatives are unavailable for pixel observations, we assume finite differences in latent space (z_{t+1} - z_t)/dt with dt=1 (frame-to-frame) are used as targets for the HNN loss, consistent with Section 3.1's statement "Otherwise, we calculated finite difference approximations."
- **Training schedule (Adam only)**: The paper states Adam optimizer with 10,000 steps for Task 5 (inheriting Section 4.1's procedure). No L-BFGS or second-order optimizer is mentioned for this task, so no warm-start schedule is needed.
- **Gym Pendulum-v0 timestep**: The default dt for Pendulum-v0 is 0.05s. We assume 100 frames correspond to 100 environment steps at this dt.
- **Desaturation method**: The paper says "desaturated" but doesn't specify the method. We assume standard luminance conversion: 0.299R + 0.587G + 0.114B.
- **Cropping**: The paper says "cropped" but doesn't specify the crop region. We assume a center crop to the region containing the pendulum before downsampling to 28×28.
- **Weight decay application**: Weight decay of 1e-5 is applied to all model parameters (autoencoder + HNN) as L2 regularization added to the loss.