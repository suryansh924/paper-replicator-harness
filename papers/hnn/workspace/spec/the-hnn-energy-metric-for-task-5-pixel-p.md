## Equations / algorithm

1. **Data Generation (Task 5: Pixel Pendulum):**
   - Generate 200 trajectories of 100 frames each using OpenAI Gym's `Pendulum-v0` environment with the "no torque" action at every timestep. The maximum absolute displacement of the pendulum arm must be constrained to $\frac{\pi}{6}$ radians.
   - Each raw observation is a $400 \times 400 \times 3$ RGB pixel image. Crop, desaturate, and downsample each frame to $28 \times 28 \times 1$.
   - Concatenate each frame with its successor so that the input tensor for the model has shape `batch x 28 x 28 x 2` (combining two consecutive frames to make velocity observable).

2. **Model Architecture:**
   - **Autoencoder:** Composed of an encoder and a decoder using fully-connected layers with `relu` activations and residual connections. Both encoder and decoder have 4 layers with 200 hidden units on all layers except the latent vector $z$, which has dimensionality 2 ($z = (z_q, z_p)$).
   - **Hamiltonian Neural Network (HNN):** Takes the 2-dimensional latent vector $z = (z_q, z_p)$ as input, passes it through a fully-connected architecture with 3 layers, 200 hidden units, and `tanh` activations, and outputs a scalar energy-like value $H_\theta(z_q, z_p)$.
   - In-graph gradients of $H_\theta$ with respect to the latent coordinates $z = (z_q, z_p)$ are computed to form the vector field:
     $$\frac{dz_q}{dt} = \frac{\partial H_\theta}{\partial z_p}, \quad \frac{dz_p}{dt} = -\frac{\partial H_\theta}{\partial z_q}$$

3. **Loss Function:**
   The composite loss function consists of three terms:
   - **HNN Loss:** $\mathcal{L}_{HNN} = \left\| \frac{\partial H_\theta}{\partial z_p} - \frac{\partial z_q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_\theta}{\partial z_q} + \frac{\partial p}{\partial t} \right\|_2^2$ (computed using finite difference approximations for time derivatives from the trajectory data).
   - **Autoencoder Loss:** $\mathcal{L}_{AE} = \|x_{\text{reconstructed}} - x_{\text{original}}\|_2^2$ (classic $L_2$ loss over pixels).
   - **Auxiliary Latent Loss:** 
     $$\mathcal{L}_{CC} = \left\| z_p^t - (z_q^t - z_q^{t+1}) \right\|_2^2$$
     where $z_p$ is the second half of $z$ and $z_q$ is the first half of $z$.

4. **Training Procedure:**
   - Optimizer: Adam optimizer with learning rate $10^{-3}$.
   - Batch size: Total number of examples (or 200 as specified in Section 4.1).
   - Weight decay: $10^{-5}$.
   - Training iterations: 10,000 gradient steps.

5. **Evaluation and Energy Metric Computation:**
   - To compute the energy metric, integrate the learned latent dynamics model using the fourth-order Runge-Kutta integrator (`scipy.integrate.solve_ivp`) with an error tolerance of $10^{-9}$, starting from a random test point in the latent space.
   - After integration in the latent space, project back to pixel space using the decoder network.
   - Compute the Mean Squared Error (MSE) between the predicted dynamics and the ground truth trajectories.
   - Multiply the resulting energy MSE by $10^3$ as specified in Table 1 formatting.

## Build order

1. **Data Pipeline:** Implement OpenAI Gym `Pendulum-v0` trajectory collection, preprocessing (crop, desaturate, downsample to $28 \times 28 \times 1$), frame concatenation to form $28 \times 28 \times 2$ inputs, and finite difference target derivative computation. Depends on gym and image processing libraries.
2. **Autoencoder & Auxiliary Loss:** Implement the fully-connected encoder/decoder networks with residual connections, `relu` activations, latent space dimension $z \in \mathbb{R}^2$, pixel reconstruction loss, and auxiliary latent loss $\mathcal{L}_{CC}$. Depends on Step 1.
3. **HNN Component:** Implement the 3-layer, 200 hidden unit, `tanh` MLP representing $H_\theta(z_q, z_p)$ and automatic differentiation to extract symplectic gradients $\frac{\partial H_\theta}{\partial z_p}$ and $-\frac{\partial H_\theta}{\partial z_q}$. Depends on Step 2.
4. **Joint Training Loop:** Implement the combined loss minimization ($\mathcal{L}_{HNN} + \mathcal{L}_{AE} + \mathcal{L}_{CC}$), Adam optimizer with learning rate $10^{-3}$, weight decay $10^{-5}$, and batch size configuration over 10,000 gradient steps. Depends on Steps 2 and 3.
5. **Latent Space Integration & Evaluation:** Implement `scipy.integrate.solve_ivp` with Runge-Kutta (RK4) at error tolerance $10^{-9}$ in the latent space, project via decoder to pixel space, compute MSE against ground truth test trajectories, and multiply by $10^3$. The scalar value to write out as `candidate_result` is the resulting HNN energy metric value for Task 5 (Pixel pendulum).

## Assumptions

- It is assumed that the random seed for environment generation and weight initialization follows standard defaults (e.g., PyTorch/NumPy default PRNG seeding) since specific random seeds are not provided in the text.