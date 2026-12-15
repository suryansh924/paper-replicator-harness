## Equations / algorithm

1. **System & Data Generation (Task 2: Ideal Pendulum)**:
   - Hamiltonian: $H = 2mgl(1 - \cos q) + \frac{l^2 p^2}{2m}$
   - Parameters: $m = 1$, $l = 1$, $g = 3$.
   - Initial coordinates $(q_0, p_0)$ sampled with total energies $H(q_0, p_0)$ uniformly distributed in the range $[1.3, 2.3]$.
   - Construct training and test sets of 25 trajectories each. Each trajectory has 30 observations; each observation is a concatenation of $(q, p)$.
   - Add Gaussian noise with standard deviation $\sigma^2 = 0.1$ to every data point.

2. **Model Architecture**:
   - Fully-connected neural network $H_\theta(q, p)$ parameterizing the Hamiltonian.
   - Architecture: 3 layers, 200 hidden units per layer, $\text{tanh}$ activation function.

3. **Training Objective & Optimization**:
   - Loss function (Equation 3): $\mathcal{L}_{HNN} = \left\| \frac{\partial H_\theta}{\partial p} - \frac{\partial q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_\theta}{\partial q} + \frac{\partial p}{\partial t} \right\|_2^2$
   - Optimizer: Adam optimizer with learning rate $10^{-3}$ and weight decay $10^{-4}$.
   - Batch size: Total number of examples in the training set (since training sets are small).
   - Training duration: 2000 gradient steps.

4. **Evaluation Metric (Energy Metric / MSE)**:
   - To determine the energy metric, integrate the trained model's dynamics according to Equation 1 (or equivalently using the ODE system $\frac{dq}{dt} = \frac{\partial H_\theta}{\partial p}$, $\frac{dp}{dt} = -\frac{\partial H_\theta}{\partial q}$) starting from a random test point.
   - Integrator: Fourth-order Runge-Kutta integrator (`scipy.integrate.solve_ivp` with `method='RK4'` or equivalent) with error tolerance set to $10^{-9}$.
   - Compute the mean squared error (MSE) between the predicted trajectory/dynamics and the ground truth trajectory over the evaluation span.
   - Multiply the resulting MSE value by $10^3$ as specified in Table 1.

## Build order

1. Implement the ideal pendulum data generator using $m=1, l=1, g=3$, sampling initial conditions within total energy range $[1.3, 2.3]$, generating 25 train and 25 test trajectories of 30 observations each, and adding Gaussian noise ($\sigma^2 = 0.1$). Depends on nothing.
2. Implement the Hamiltonian Neural Network (HNN) architecture comprising 3 layers with 200 hidden units and $\text{tanh}$ activations, taking $(q, p)$ as input and outputting a scalar $H_\theta$, with automatic differentiation to compute input gradients $\frac{\partial H_\theta}{\partial p}$ and $\frac{\partial H_\theta}{\partial q}$. Depends on Step 1.
3. Implement the training loop using the Adam optimizer (learning rate $10^{-3}$, weight decay $10^{-4}$, batch size equal to total training samples) for 2000 gradient steps optimizing $\mathcal{L}_{HNN}$. Depends on Step 2.
4. Implement the evaluation pipeline using `scipy.integrate.solve_ivp` with RK4 and tolerance $10^{-9}$ to simulate trajectories from random test points, compute the MSE between predicted and ground-truth dynamics, and multiply by $10^3$ to write out the final `candidate_result` scalar. Depends on Step 3.

## Assumptions

- The random seed for generating initial trajectories and network weight initialization is set to a default value (e.g., `seed=0`) since the paper does not specify a seed.