## Equations / algorithm

1. **Data Generation (Task 5: Pixel Pendulum):**
   - Environment: OpenAI Gym `Pendulum-v0`.
   - Generate 200 trajectories of 100 frames each by choosing the "no torque" action (action = 0.0) at every timestep.
   - Requirement: maximum absolute displacement of the pendulum arm is $\frac{\pi}{6}$ radians.
   - Preprocessing: start from $400 \times 400 \times 3$ RGB pixel observations, crop, desaturate, and downsample to $28 \times 28 \times 1$ frames.
   - Frame stacking: concatenate each frame with its successor so the input tensor has shape $(batch, 28, 28, 2)$.

2. **Model Architecture:**
   - **Autoencoder:** Encoder and decoder are composed of four fully-connected layers with `relu` activations and residual connections. Hidden units = 200 on all layers except the latent vector $z$, where latent dimension = 2. Let $z = (z_q, z_p)$ where $z_q$ is the first half (dimension 1) and $z_p$ is the second half (dimension 1).
   - **Hamiltonian Neural Network (HNN):** Parameterizes the Hamiltonian function $H_\theta(z)$ using a neural network with 3 layers, 200 hidden units, and `tanh` activations. Input is the latent vector $z = (z_q, z_p)$.

3. **Loss Functions:**
   - **HNN Loss:** $\mathcal{L}_{HNN} = \left\| \frac{\partial H_\theta}{\partial z_p} - \frac{\partial z_q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_\theta}{\partial z_q} + \frac{\partial z_p}{\partial t} \right\|_2^2$
   - **Autoencoder Reconstruction Loss:** $L_2$ loss over pixels.
   - **Auxiliary Latent Loss:** $\mathcal{L}_{CC} = \left\| z_p^t - (z_q^t - z_q^{t+1}) \right\|_2$
   - **Total Loss:** Combination of HNN loss, autoencoder pixel $L_2$ loss, and the auxiliary loss $\mathcal{L}_{CC}$.

4. **Training Procedure:**
   - Optimizer: Adam optimizer with learning rate $10^{-3}$.
   - Weight decay: $10^{-5}$.
   - Batch size: total number of examples (or batch size corresponding to the dataset size, with 200 trajectories of 100 frames). Specifically, following Section 4.1/5.1 training settings, train for 10,000 gradient steps.

## Build order

1. Build the OpenAI Gym `Pendulum-v0` data generation pipeline to produce 200 trajectories of 100 frames with zero torque, cropping/downsampling to $28 \times 28 \times 1$ and stacking consecutive frames to form $(28, 28, 2)$ inputs.
2. Build the autoencoder network (4 fully-connected layers with `relu`, residual connections, 200 hidden units, and 2-dimensional latent space $z = (z_q, z_p)$) along with the pixel reconstruction loss and auxiliary latent loss $\mathcal{L}_{CC}$.
3. Build the HNN module taking latent coordinates $z$ as input, computing the scalar $H_\theta(z)$, and using in-graph automatic differentiation to compute gradients $\frac{\partial H_\theta}{\partial z_p}$ and $\frac{\partial H_\theta}{\partial z_q}$.
4. Combine the autoencoder and HNN into the joint model trained with Adam (learning rate $10^{-3}$, weight decay $10^{-5}$) for 10,000 steps using finite-difference or temporal derivative targets for $\frac{\partial z_q}{\partial t}$ and $\frac{\partial z_p}{\partial t}$.
5. Compute the HNN train loss (the first component of the multi-term loss function evaluated over the training set) and multiply by $10^3$. Write out this final scalar value as `candidate_result`.

## Assumptions

- The training duration for Task 5 follows the 10,000 gradient step schedule specified in Section 4.1 for multi-coordinate/pixel tasks, combined with the $10^{-5}$ weight decay specified in Section 5.1.