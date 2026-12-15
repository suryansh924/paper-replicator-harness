## Equations / algorithm

1. **System & Data Generation (Task 1: Ideal Mass-Spring)**:
   - Hamiltonian: $H = \frac{1}{2}kq^2 + \frac{p^2}{2m}$ with $k = m = 1$.
   - Initial coordinates $(q_0, p_0)$ sampled such that total energies are uniformly distributed in $[0.2, 1]$.
   - Construct training and test sets of 25 trajectories each. Each trajectory has 30 observations; each observation is a concatenation of $(q, p)$.
   - Add Gaussian noise with standard deviation $\sigma^2 = 0.1$ to every data point.

2. **Model Architecture**:
   - Baseline NN: A fully-connected neural network with 3 layers, 200 hidden units, and `tanh` activations that takes vector input $(q, p)$ and outputs vector $(\frac{\partial q}{\partial t}, \frac{\partial p}{\partial t})$.
   - Hamiltonian NN (HNN): A fully-connected neural network representing $H_\theta(q, p)$ with 3 layers, 200 hidden units, and `tanh` activations. Takes $(q, p)$, computes scalar energy, and takes in-graph gradients to yield predictions via Equation 2:
     $$\frac{dq}{dt} = \frac{\partial H_\theta}{\partial p}, \quad \frac{dp}{dt} = -\frac{\partial H_\theta}{\partial q}$$

3. **Training Procedure**:
   - Optimizer: Adam with learning rate $10^{-3}$.
   - Weight decay: $10^{-4}$ (applied to the first three tasks per Appendix A).
   - Batch size: Total number of examples in the training set (small training sets).
   - Training duration: 2000 gradient steps.

4. **Loss Function ($L_2$ train loss)**:
   - For the baseline model, Mean Squared Error between predicted time derivatives and target time derivatives.
   - For the HNN model, the $L_2$ loss from Equation 3:
     $$\mathcal{L}_{HNN} = \left\| \frac{\partial H_\theta}{\partial p} - \frac{\partial q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_\theta}{\partial q} + \frac{\partial p}{\partial t} \right\|_2^2$$
   - The reported baseline train loss for Task 1 is multiplied by $10^3$.

## Build order

1. **Data Generation Module**: Implement the ideal mass-spring trajectory simulator using the Hamiltonian in Eq. 4 with $k=m=1$, sample initial coordinates for 25 training trajectories of 30 observations each, and add Gaussian noise ($\sigma^2 = 0.1$). Depends on nothing.
2. **Baseline Neural Network**: Implement a 3-layer feedforward neural network with 200 hidden units and `tanh` activations mapping $(q, p) \to (\frac{dq}{dt}, \frac{dp}{t})$. Depends on Step 1.
3. **Training Loop**: Implement training using the Adam optimizer with learning rate $10^{-3}$, batch size equal to the full training set size, weight decay $10^{-4}$, and run for 2000 gradient steps. Depends on Step 2.
4. **Evaluation & Metric Extraction**: Compute the final $L_2$ train loss over the training dataset, multiply the resulting scalar by $10^3$, and write out this exact scalar value as `candidate_result`. Depends on Step 3.

## Assumptions

- The random seed for data generation and weight initialization is fixed to a default value (e.g., `0`) to ensure deterministic reproduction of the exact loss value within the stated tolerance.