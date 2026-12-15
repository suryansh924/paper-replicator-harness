## Equations / algorithm

To reproduce the HNN energy metric for Task 1 (Ideal mass-spring), implement the following pipeline:

1. **System Definition & Data Generation**:
   - System: Frictionless mass-spring system with Hamiltonian $H = \frac{1}{2}kq^2 + \frac{p^2}{2m}$.
   - Parameters: $k = 1$, $m = 1$.
   - Initial coordinates $(q_0, p_0)$ sampled such that total energies $H$ are uniformly distributed between $[0.2, 1]$.
   - Construct training and test sets of 25 trajectories each. Each trajectory consists of 30 observations where each observation is a concatenation of $(q, p)$.
   - Add Gaussian noise with standard deviation $\sigma^2 = 0.1$ (variance 0.1, standard deviation $\sigma = \sqrt{0.1}$) to every data point.

2. **Network Architecture**:
   - Fully connected neural network parameterizing the Hamiltonian $H_\theta(q, p)$.
   - Architecture: 3 layers, 200 hidden units per layer, with `tanh` activations.

3. **Training Procedure**:
   - Optimizer: Adam with learning rate $10^{-3}$.
   - Batch size: Total number of examples in the training set (full-batch training over trajectories/observations).
   - Weight decay: $10^{-4}$ (as specified in Appendix A for the first three tasks).
   - Loss function (Equation 3):
     $$\mathcal{L}_{HNN} = \left\| \frac{\partial H_\theta}{\p_p} - \frac{\partial q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_\theta}{\partial q} + \frac{\partial p}{\partial t} \right\|_2^2$$
     where analytic time derivatives are used as targets (or finite difference approximations if analytic are unavailable).
   - Training duration: 2000 gradient steps.

4. **Evaluation & Energy Metric Calculation**:
   - To determine the energy metric, integrate the trained model according to Equation 1 (or the Hamiltonian equations of motion $\frac{dq}{dt} = \frac{\partial H}{\partial p}$, $\frac{dp}{dt} = -\frac{\partial H}{\partial q}$) starting from a random test point using the fourth-order Runge-Kutta integrator (`scipy.integrate.solve_ivp`) with error tolerance set to $10^{-9}$.
   - Compute the mean squared error (MSE) between the true total energies and predicted total energies over the integrated trajectory.
   - Multiply the resulting MSE value by $10^3$ as specified by Table 1 convention.

## Build order

1. **Data Generation Module**: Implement the mass-spring trajectory simulator using $H = \frac{1}{2}kq^2 + \frac{p^2}{2m}$ ($k=1, m=1$), sampling initial states for energies in $[0.2, 1]$, generating 25 train and 25 test trajectories of 30 observations each, and adding Gaussian noise ($\sigma^2 = 0.1$). Depends on nothing.
2. **HNN Architecture Module**: Implement the 3-layer, 200-hidden-unit `tanh` neural network $H_\theta(q, p)$ supporting automatic differentiation to compute input gradients $\frac{\partial H_\theta}{\partial q}$ and $\frac{\partial H_\theta}{\partial p}$. Depends on Step 1.
3. **Training Loop**: Implement the full-batch Adam optimizer training loop with learning rate $10^{-3}$, weight decay $10^{-4}$, 2000 gradient steps, and loss function $\mathcal{L}_{HNN}$. Depends on Step 2.
4. **Integration & Evaluation Pipeline**: Implement trajectory integration using `scipy.integrate.solve_ivp` (RK4, tolerance $10^{-9}$) governed by HNN gradients, compute true vs. predicted total energy MSE over test points, and multiply by $10^3$. Depends on Step 3.
5. **Candidate Result Generation**: Execute the complete pipeline and output the final scalar value `candidate_result`, defined as the HNN energy metric (MSE between true and predicted total energies multiplied by $10^3$) for Task 1, corresponding to Table 1's reported value for the HNN model on Ideal mass-spring. Depends on Step 4.

## Assumptions

- The noise variance specification $\sigma^2 = 0.1$ is interpreted as Gaussian noise with standard deviation $\sigma = \sqrt{0.1}$ added independently to each coordinate component of every data point.