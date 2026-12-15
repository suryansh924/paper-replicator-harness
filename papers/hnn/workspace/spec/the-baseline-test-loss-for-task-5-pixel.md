## Equations / algorithm

1. **Data Generation (Task 5: Pixel Pendulum)**:
   - Environment: OpenAI Gym's `Pendulum-v0`.
   - Trajectories: Generate 200 trajectories of 100 frames each using the "no torque" action at every timestep. Each observation starts from a $400 \times 400 \times 3$ RGB pixel image.
   - Preprocessing: Crop, desaturate, and downsample each observation to $28 \times 28 \times 1$ frames.
   - Input Tensor Format: Concatenate each frame with its successor so that the input to the model is a tensor of shape $\text{batch} \times 28 \times 28 \times 2$.

2. **Model Architecture**:
   - **Autoencoder**: Fully-connected layers with ReLU activations and residual connections. Both encoder and decoder are composed of 4 layers with 200 hidden units, except for the latent vector $z$, which has 2 units ($z = (z_q, z_p)$).
   - **Hamiltonian Neural Network (HNN)**: Consists of 3 layers, 200 hidden units, and tanh activations. It takes latent coordinates $z = (z_q, z_p)$ as input, outputs a scalar energy-like value $H_	heta(z)$, and computes in-graph gradients with respect to $z$ to yield vector field estimates $\left(\frac{\partial H_	heta}{\partial z_p}, -\frac{\partial H_	heta}{\partial z_q}\right)$.

3. **Loss Functions**:
   - **HNN Loss**: $L_{\text{HNN}} = \left\| \frac{\partial H_	heta}{\partial z_p} - \frac{\partial z_q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_	heta}{\partial z_q} + \frac{\partial z_p}{\partial t} \right\|_2^2$
   - **Autoencoder Reconstruction Loss**: $L_2$ loss over pixels.
   - **Auxiliary Latent Loss**: $L_{\text{CC}} = \left\| z_p^t - (z_q^t - z_q^{t+1}) \right\|_2$
   - **Combined Loss**: Sum of HNN loss, pixel autoencoder loss, and auxiliary loss.

4. **Optimization Schedule**:
   - Optimizer: Adam optimizer with learning rate $10^{-3}$.
   - Weight Decay: $10^{-5}$.
   - Batch Size: Total number of training examples (full batch over the small training set).
   - Training Duration: 2,000 gradient steps.

5. **Evaluation Metric**:
   - Baseline Test Loss: Computed as the mean squared error (or corresponding $L_2$ regression loss) evaluated on the test set for the baseline neural network predicting dynamics directly.

## Build order

1. **Data Generation Module**: Implement OpenAI Gym `Pendulum-v0` trajectory collection, cropping, desaturation, downsampling to $28 \times 28 \times 1$, and frame concatenation to produce $\text{batch} \times 28 \times 28 \times 2$ tensors.
2. **Autoencoder Module**: Implement the fully-connected encoder-decoder with residual connections, 200 hidden units, ReLU activations, and a 2-unit latent space $z = (z_q, z_p)$, along with the auxiliary loss $L_{\text{CC}}$ and pixel $L_2$ loss.
3. **Baseline Neural Network Module**: Implement the baseline fully-connected neural network (3 layers, 200 hidden units, tanh activations) that takes input $(q, p)$ or latent coordinates and directly predicts time derivatives $\left(\frac{\partial q}{\partial t}, \frac{\partial p}{\partial t}\right)$.
4. **Training Pipeline**: Set up the Adam optimizer (learning rate $10^{-3}$, weight decay $10^{-5}$, full batch size) to train the baseline model for 2,000 gradient steps on the training set.
5. **Evaluation & Target Output**: Evaluate the trained baseline model on the test set, compute the baseline test loss, multiply by $10^3$, and write out the resulting scalar as `candidate_result`.

## Assumptions

- It is assumed that the baseline test loss evaluated in Table 1 corresponds to the standard $L_2$ error metric computed over the test set predictions for the baseline architecture trained via the specified Adam schedule.