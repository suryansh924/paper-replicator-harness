## Equations / algorithm

1. **System & Data Generation (Task 2: Ideal Pendulum)**:
   - Hamiltonian: $H = 2mgl(1 - \cos q) + \frac{l^2 p^2}{2m}$
   - Parameters: $m = 1$, $l = 1$, $g = 3$.
   - Initial coordinates $(q_0, p_0)$ sampled with total energies in the range $[1.3, 2.3]$.
   - Construct training and test sets of 25 trajectories each, with 30 observations per trajectory. Add Gaussian noise with standard deviation $\sigma^2 = 0.1$ to every data point.

2. **Model Architecture**:
   - Fully-connected neural network with 3 layers, 200 hidden units, and `tanh` activations, parameterizing the scalar function $H_\theta(q, p)$.

3. **Loss Function**:
   - $\mathcal{L}_{HNN} = \left\| \frac{\partial H_\theta}{\partial p} - \frac{\partial q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_\theta}{\partial q} + \frac{\partial p}{\partial t} \right\|_2^2$
   - Target time derivatives $\frac{\partial q}{\partial t}$ and $\frac{\partial p}{\partial t}$ computed analytically from the true equations of motion derived from $H$.

4. **Training Procedure**:
   - Optimizer: Adam with learning rate $10^{-3}$ and weight decay $10^{-4}$.
   - Batch size: Total number of examples (full batch since training set is small).
   - Training duration: 2000 gradient steps.

5. **Evaluation Metric**:
   - Compute $L_2$ test loss across the test set trajectories as defined in Table 1.
   - Multiply the resulting average test loss by $10^3$.

## Build order

1. **Data Generator**: Implement the Ideal Pendulum trajectory generator using the given Hamiltonian, parameters ($m=1, l=1, g=3$), energy range $[1.3, 2.3]$, trajectory count (25 train, 25 test), observations per trajectory (30), and Gaussian noise ($\sigma^2 = 0.1$). Depends on nothing.
2. **HNN Model**: Implement a 3-layer fully-connected neural network with 200 hidden units, `tanh` activations, taking input $(q, p)$ and outputting a scalar $H_\theta$. Depends on step 1.
3. **Loss Function & Training Loop**: Implement the HNN loss computing in-graph gradients $\frac{\partial H_\theta}{\partial p}$ and $\frac{\partial H_\theta}{\partial q}$ against analytical time derivatives, and train using the Adam optimizer with learning rate $10^{-3}$, weight decay $10^{-4}$, full batch size, and 2000 gradient steps. Depends on step 2.
4. **Test Evaluation & Scaling**: Evaluate the trained model on the test set to compute the $L_2$ test loss, multiply by $10^3$, and write out this scalar as `candidate_result`. Depends on step 3.

## Assumptions

- The initial coordinate sampling distribution for energies in $[1.3, 2.3]$ uses uniform random sampling over phase space coordinates that yield total energies within that range.