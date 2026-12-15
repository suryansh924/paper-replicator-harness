## Equations / algorithm

1. **System & Data Generation (Task 1: Ideal Mass-Spring):**
   - Hamiltonian: $H = \frac{1}{2}kq^2 + \frac{p^2}{2m}$ with $k = 1, m = 1$.
   - Sample initial coordinates with total energies uniformly distributed between $[0.2, 1]$.
   - Construct training and test sets of 25 trajectories each. Each trajectory has 30 observations; each observation is a concatenation of $(q, p)$.
   - Add Gaussian noise with standard deviation $\sigma^2 = 0.1$ to every data point (note: the paper writes $\sigma^2 = 0.1$, which standardly implies variance $0.1$ or std dev $\sqrt{0.1}$ or $0.1$; we assume standard deviation $\sigma = 0.1$ as per text "standard deviation $\sigma^2 = 0.1$").
   - Use analytic time derivatives as targets: $\frac{\partial q}{\partial t} = \frac{\partial H}{\partial p} = \frac{p}{m}$, $\frac{\partial p}{\partial t} = -\frac{\partial H}{\partial q} = -kq$.

2. **HNN Architecture:**
   - Fully-connected neural network $H_\theta(q, p)$ parameterizing the Hamiltonian.
   - Architecture: 3 layers, 200 hidden units, `tanh` activations.
   - Forward pass computes $H_\theta(q, p)$, then takes in-graph gradients with respect to inputs $(q, p)$ to obtain predicted derivatives:
     $$\frac{\partial \hat{q}}{\partial t} = \frac{\partial H_\theta}{\partial p}, \quad \frac{\partial \hat{p}}{\partial t} = -\frac{\partial H_\theta}{\partial q}$$

3. **Loss Function:**
   $$\mathcal{L}_{HNN} = \left\| \frac{\partial H_\theta}{\partial p} - \frac{\partial q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_\theta}{\partial q} + \frac{\partial p}{\partial t} \right\|_2^2$$

4. **Optimization:**
   - Optimizer: Adam (`torch.optim.Adam` or equivalent).
   - Learning rate: $10^{-3}$.
   - Weight decay: $10^{-4}$.
   - Batch size: Total number of training examples (batch size = $25 \times 30 = 750$).
   - Training duration: 2000 gradient steps.

5. **Evaluation:**
   - Compute $L_2$ test loss across the test set observations by evaluating $\mathcal{L}_{HNN}$ on test data.
   - Multiply the resulting mean test loss by $10^3$.

## Build order

1. **Data Simulator**: Implement the ideal mass-spring trajectory generator using the analytic Hamiltonian equations, sampling initial conditions in energy range $[0.2, 1]$, generating 25 train and 25 test trajectories of 30 steps each, and adding Gaussian noise with standard deviation $0.1$.
2. **HNN Model**: Implement a 3-layer fully-connected neural network with 200 hidden units and `tanh` activations that takes $(q, p)$ as input and outputs a scalar $H_\theta$, supporting automatic differentiation to compute input gradients $\frac{\partial H_\theta}{\partial q}$ and $\frac{\partial H_\theta}{\partial p}$.
3. **Loss & Training Loop**: Implement the $\mathcal{L}_{HNN}$ mean squared error loss between predicted derivatives and target derivatives, configured with Adam optimizer (learning rate $10^{-3}$, weight decay $10^{-4}$), batch size equal to total training examples, trained for 2000 steps.
4. **Evaluation and Final Output**: Evaluate the trained HNN on the test set to compute the mean $L_2$ test loss across all test observations, multiply this value by $10^3$, and write out this scalar as `candidate_result`.

## Assumptions

- The noise notation "standard deviation $\sigma^2 = 0.1$" in the text is interpreted operationally as standard deviation $\sigma = 0.1$ applied element-wise as Gaussian noise to $(q, p)$ coordinates.