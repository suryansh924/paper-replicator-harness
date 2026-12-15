## Equations / algorithm

Task 5 (Pixel Pendulum) combines an autoencoder with a Hamiltonian Neural Network (HNN) to model pendulum dynamics from pixel observations. 

1. **Data Generation**: Generate 200 trajectories of 100 frames each using OpenAI Gym's `Pendulum-v0` environment (with the "no torque" action at every timestep, requiring max absolute displacement of the pendulum arm to be $\pi/6$ radians). Start from $400 \times 400 \times 3$ RGB pixel observations, crop, desaturate, and downsample to $28 \times 28 \times 1$ frames. Concatenate each frame with its successor so the input tensor has shape $\text{batch} \times 28 \times 28 \times 2$.

2. **Model Architecture**:
   - **Autoencoder**: Both the encoder and decoder are composed of four fully-connected layers with ReLU activations and residual connections, using 200 hidden units on all layers except the latent vector $z$, which has dimension 2 ($z = (z_q, z_p)$).
   - **HNN Component**: Takes the 2-dimensional latent vector $z = (z_q, z_p)$ as input, passes it through a multi-layer perceptron with 3 layers, 200 hidden units, and tanh activations to output a scalar Hamiltonian $H_\theta(z)$.

3. **Loss Function**: The composite loss function for Task 5 consists of three terms:
   $$\mathcal{L} = \mathcal{L}_{HNN} + \mathcal{L}_{AE} + \mathcal{L}_{CC}$$
   - HNN Loss: $\mathcal{L}_{HNN} = \left\| \frac{\partial H_\theta}{\partial z_p} - \frac{\partial z_q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_\theta}{\partial z_q} + \frac{\partial z_p}{\partial t} \right\|_2^2$
   - Autoencoder Loss ($L_2$ loss over pixels): $\mathcal{L}_{AE} = \| \mathbf{x}_{recon} - \mathbf{x}_{target} \|_2^2$
   - Auxiliary Latent Space Loss: $\mathcal{L}_{CC} = \left\| z_p^t - (z_q^t - z_q^{t+1}) \right\|_2^2$

4. **Optimization**: Train using the Adam optimizer with learning rate $10^{-3}$, batch size equal to the total number of examples, weight decay of $10^{-5}$, and trained for 2000 gradient steps.

5. **Baseline Model**: The baseline neural network takes the latent/state input and directly predicts the vector $(\partial z_q/\partial t, \partial z_p/\partial t)$ using the same architecture (three layers, 200 hidden units, tanh activations, trained with Adam, learning rate $10^{-3}$, 2000 steps).

6. **Baseline Train Loss Metric**: The baseline train loss is computed across the training set as the mean squared error of the vector prediction. Per Table 1, the baseline train loss for Task 5, when multiplied by $10^3$, is reported as 18.

## Build order

1. Implement the OpenAI Gym `Pendulum-v0` data generation pipeline to collect 200 trajectories of 100 frames with the specified preprocessing (crop, desaturate, downsample to $28 \times 28 \times 1$, frame concatenation to form $28 \times 28 \times 2$ inputs).
2. Build the autoencoder network (encoder and decoder with 4 fully-connected layers, ReLU activations, residual connections, 200 hidden units, and a 2D latent space $z$). Depends on Step 1.
3. Build the baseline neural network mapping input states to time derivatives $(\partial z_q/\partial t, \partial z_p/\partial t)$ using 3 layers, 200 hidden units, and tanh activations. Depends on Step 2.
4. Implement the composite loss function and training loop for the baseline model using the Adam optimizer (learning rate $10^{-3}$, weight decay $10^{-5}$, batch size equal to total examples, 2000 gradient steps). Depends on Step 3.
5. Compute and output the baseline train loss for Task 5 (evaluated as the mean squared error over the training set), scaled by multiplying by $10^3$, as the final scalar `candidate_result`. Depends on Step 4.

## Assumptions

- Weight decay of $10^{-5}$ is applied specifically during the joint training of the autoencoder and baseline/HNN components for Task 5 as stated in Appendix C.
- The exact train/test split ratio follows the standard configuration used for synthetic tasks unless otherwise specified (80/20 split over trajectories).
- Finite difference approximations are used for target time derivatives $\partial z_q/\partial t$ and $\partial z_p/\partial t$ from adjacent frames when analytic derivatives are unavailable in pixel/latent space.