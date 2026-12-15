## Equations / algorithm

Task 5 (Pixel Pendulum) combines an autoencoder with a Hamiltonian Neural Network (HNN) to model pendulum dynamics from pixel observations. 

1. **Data Generation & Preprocessing**: 
   - Environment: OpenAI Gym's `Pendulum-v0`.
   - Generate 200 trajectories of 100 frames each by choosing the "no torque" action at every timestep, with maximum absolute displacement of the pendulum arm restricted to $\frac{\pi}{6}$ radians.
   - Observation format: Start from $400 \times 400 \times 3$ RGB pixel observations, crop, desaturate, and downsample to $28 \times 28 \times 1$ frames.
   - Temporal pairing: Concatenate each frame with its successor so that the input tensor shape is `batch x 28 x 28 x 2`.

2. **Model Architecture**:
   - **Autoencoder**: Both encoder and decoder are composed of four fully-connected layers with `relu` activations and residual connections. All layers use 200 hidden units, except the latent vector $z$ which has 2 units ($z = (z_q, z_p)$).
   - **HNN Component**: Takes the latent state $z = (z_q, z_p)$ as input, passes it through a fully-connected architecture with 3 layers, 200 hidden units, and `tanh` activations to parameterize the scalar Hamiltonian $H_\theta(z_q, z_p)$.
   - **Symplectic Gradient**: Computes the time derivatives in latent space via Equation 2:
     $$\frac{dz_q}{dt} = \frac{\partial H_\theta}{\partial z_p}, \quad \frac{dz_p}{dt} = -\frac{\partial H_\theta}{\partial z_q}$$

3. **Loss Function**:
   - Composed of three terms: 
     $$\mathcal{L} = \mathcal{L}_{HNN} + \mathcal{L}_{AE} + \mathcal{L}_{CC}$$
     - HNN loss ($\mathcal{L}_{HNN}$): $L_2$ loss between predicted latent derivatives and target latent derivatives (obtained via autoencoder encoding of successive frames).
     - Autoencoder loss ($\mathcal{L}_{AE}$): $L_2$ loss over pixels between reconstructed frames and original frames.
     - Auxiliary loss ($\mathcal{L}_{CC}$): 
       $$\mathcal{L}_{CC} = \left\| z_p^t - (z_q^t - z_q^{t+1}) \right\|_2$$

4. **Training Procedure**:
   - Optimizer: Adam optimizer with learning rate $10^{-3}$.
   - Weight decay: $10^{-5}$ applied to all weights.
   - Batch size: Total number of examples (or batch size 200 following Section 4.1/Appendix C conventions).
   - Gradient steps: Trained for 10,000 gradient steps (following Section 4.1).

## Build order

1. **Data Pipeline Module**: Implement Gym trajectory generation, frame cropping, desaturation, downsampling to $28 \times 28 \times 1$, and stacking of consecutive frames into `28 x 28 x 2` tensors. Depends on `gym` and image processing libraries.
2. **Autoencoder Module**: Implement the 4-layer fully-connected encoder and decoder with `relu` activations, residual connections, 200 hidden units, and a 2-dimensional latent space $z$. Depends on Step 1.
3. **HNN Module**: Implement the Hamiltonian parameterization network taking latent states $(z_q, z_p)$ to output scalar $H_\theta$, and compute in-graph gradients $\frac{\partial H_\theta}{\partial z_p}$ and $\frac{\partial H_\theta}{\partial z_q}$. Depends on Step 2.
4. **Combined Loss Module**: Implement the composite loss function combining pixel reconstruction loss ($\mathcal{L}_{AE}$), HNN gradient loss ($\mathcal{L}_{HNN}$), and auxiliary latent consistency loss ($\mathcal{L}_{CC}$). Depends on Steps 2 and 3.
5. **Training Loop & Evaluation**: Implement the Adam optimizer with learning rate $10^{-3}$, weight decay $10^{-5}$, train for 10,000 steps, evaluate test loss by computing the HNN test loss multiplied by $10^3$. Depends on Step 4.
6. **Final Execution**: Execute the training and evaluation pipeline, extracting the HNN test loss value, multiplying by $10^3$, and writing out the resulting scalar as `candidate_result`.

## Assumptions

- An unstated random seed for environment generation and weight initialization is resolved by using a default seed (e.g., `seed=0`) as the paper does not specify one.