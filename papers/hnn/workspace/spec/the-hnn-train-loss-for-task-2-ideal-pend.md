## Equations / algorithm

1. **System Definition (Task 2: Ideal Pendulum)**:
   The system is defined by position $q$ and momentum $p$. The true Hamiltonian is:
   $$H = 2mgl(1 - \cos q) + \frac{l^2 p^2}{2m}$|
   Parameters: $m = 1$, $l = 1$, $g = 3$.
   Initial coordinates are sampled with total energies in the range $[1.3, 2.3]$.
   Training and test sets consist of 25 trajectories each, with 30 observations per trajectory, with Gaussian noise added with standard deviation $\sigma^2 = 0.1$ to every data point.

2. **HNN Architecture and Loss**:
   - Model: A fully-connected neural network with 3 layers, 200 hidden units, and $\text{tanh}$ activations, parameterizing the scalar function $H_\theta(q, p)$.
   - Forward pass: Computes $H_\theta(q, p)$, then takes in-graph gradients with respect to input coordinates $(q, p)$ to obtain:
     $$\frac{\partial H_\theta}{\partial p}, \quad \frac{\partial H_\theta}{\partial q}$$
   - Loss function (Equation 3):
     $$\mathcal{L}_{HNN} = \left\| \frac{\partial H_\theta}{\partial p} - \frac{\partial q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_\theta}{\partial q} + \frac{\partial p}{\partial t} \right\|_2^2$$

3. **Training Procedure**:
   - Optimizer: Adam with learning rate $10^{-3}$.
   - Batch size: Total number of examples in the training set.
   - Weight decay: $10^{-4}$ (as specified in Appendix A for the first three tasks).
   - Training duration: 2,000 gradient steps.

## Build order

1. **Dataset Generation**: Implement the Ideal Pendulum simulator using parameters $m=1, l=1, g=3$, sampling initial conditions for total energy in $[1.3, 2.3]$, integrating via Runge-Kutta to generate 25 train and 25 test trajectories of 30 observations each, and adding Gaussian noise ($\sigma^2 = 0.1$). Depends on nothing.
2. **HNN Model Construction**: Build a 3-layer fully-connected neural network with 200 hidden units, $\text{tanh}$ activations, taking $(q, p)$ as input and outputting a scalar $H_\theta(q, p)$, supporting automatic differentiation to compute input gradients. Depends on Step 1.
3. **Loss Function and Training Loop**: Implement the $L_2$ gradient matching loss ($\mathcal{L}_{HNN}$) and set up the Adam optimizer with learning rate $10^{-3}$, batch size equal to total examples, weight decay $10^{-4}$, and run training for 2,000 gradient steps. Depends on Step 2.
4. **Evaluation and Output**: Compute the final train loss over the training dataset, multiply by $10^3$, and write out this scalar value as `candidate_result`. Depends on Step 3.

## Assumptions

- The random seed for data generation, weight initialization, and batch sampling is unstated in the paper; a default seed (e.g., 0) is assumed for reproducibility.