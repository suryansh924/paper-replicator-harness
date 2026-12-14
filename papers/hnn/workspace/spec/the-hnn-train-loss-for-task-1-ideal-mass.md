## Equations / algorithm

1. **Data Generation (Task 1: Ideal Mass-Spring)**:
   - Hamiltonian: $H = \frac{1}{2} k q^2 + \frac{p^2}{2m}$ with $k = 1$, $m = 1$.
   - Sample initial coordinates with total energies uniformly distributed in $[0.2, 1]$.
   - Construct training and test sets of 25 trajectories each, with 30 observations per trajectory. Each observation is a concatenation of $(q, p)$.
   - Add Gaussian noise with standard deviation $\sigma^2 = 0.1$ (or $\sigma = \sqrt{0.1}$) to every data point.

2. **HNN Architecture and Loss**:
   - Model: 3 layers, 200 hidden units, $\tanh$ activations, mapping inputs $(q, p)$ to a scalar $H_\theta(q, p)$.
   - Symplectic gradient targets: $\frac{\partial q}{\partial t} = \frac{\partial H_\theta}{\partial p}$ and $\frac{\partial p}{\partial t} = -\frac{\partial H_\theta}{\partial q}$.
   - Loss function (Equation 3): $\mathcal{L}_{HNN} = \left\| \frac{\partial H_\theta}{\partial p} - \frac{\partial q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_\theta}{\partial q} + \frac{\partial p}{\partial t} \right\|_2^2$.

3. **Training Procedure**:
   - Optimizer: Adam with learning rate $10^{-3}$.
   - Batch size: Total number of examples in the training set (full batch).
   - Weight decay: $10^{-4}$ (as noted in Appendix A for the first three tasks).
   - Training duration: 2000 gradient steps.

## Build order

1. **Dataset Generator**: Implement the ideal mass-spring system data generation following Task 1 specifications ($k=m=1$, energy range $[0.2, 1]$, 25 training trajectories of 30 observations, Gaussian noise $\sigma = \sqrt{0.1}$). Depends on nothing.
2. **HNN Model**: Construct the 3-layer fully connected neural network with 200 hidden units and $\tanh$ activations that takes $(q, p)$ and outputs a scalar $H_\theta(q, p)$. Depends on Step 1.
3. **Loss Function and Autograd**: Implement the in-graph gradient computation of $\frac{\partial H_\theta}{\partial q}$ and $\frac{\partial H_\theta}{\partial p}$ and evaluate the $L_2$ training loss $\mathcal{L}_{HNN}$. Depends on Step 2.
4. **Trainer**: Configure the Adam optimizer with learning rate $10^{-3}$, weight decay $10^{-4}$, and full-batch size, running for 2000 gradient steps. Depends on Step 3.
5. **Evaluation and Final Output**: Compute the final train loss over the training dataset, multiply by $10^3$, and write out this single scalar as `candidate_result`. Depends on Step 4.

## Assumptions

- The noise standard deviation parameter $\sigma^2 = 0.1$ stated in the paper is interpreted as variance $\sigma^2 = 0.1$ (standard deviation $\sigma = \sqrt{0.1}$), following standard Gaussian noise addition conventions.