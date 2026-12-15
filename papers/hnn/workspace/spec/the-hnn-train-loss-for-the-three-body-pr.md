## Equations / algorithm

1. **Model Architecture**: A fully-connected neural network representing the Hamiltonian function $H_\theta(q, p)$ with 3 layers, 200 hidden units, and `tanh` activation functions.
2. **HNN Loss Function**: Given input coordinate pairs $(q, p)$ and their time derivatives $(\frac{\partial q}{\partial t}, \frac{\partial p}{\partial t})$, the loss is computed as the $L_2$ error between the network's gradient predictions and the target derivatives (Equation 3 from the paper):
   $$\mathcal{L}_{HNN} = \left\| \frac{\partial H_\theta}{\partial p} - \frac{\partial q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_\theta}{\partial q} + \frac{\partial p}{\partial t} \right\|_2^2$$
   where $\frac{\partial H_\theta}{\partial p}$ and $\frac{\partial H_\theta}{\partial q}$ are obtained via in-graph automatic differentiation of the scalar output $H_\theta(q, p)$ with respect to inputs $p$ and $q$.
3. **Training Schedule**: 
   - Optimizer: Adam optimizer with learning rate $10^{-3}$.
   - Weight decay: $10^{-4}$ (following Task 1-3 settings as stated in Appendix A, or no weight decay as noted in Appendix B).
   - Batch size: Total number of examples in the training set or 200.
   - Epochs / Gradient Steps: Trained for the specified number of steps (e.g., 10,000 gradient steps as in Task 4/Appendix B setup, or 2,000 for standard tasks).
   - Warm-start phase: 500 steps of Adam at learning rate $10^{-3}$ to stabilize initial parameter values before full training iterations.
4. **Target Metric Calculation**: The HNN train loss multiplied by $10^2$ for the three body problem (Table 2).

## Build order

1. **Data Generation / Loading**: Implement or load the three-body problem dataset consisting of position and momentum coordinate trajectories with corresponding analytic or finite-difference time derivatives $(\frac{\partial q}{\partial t}, \frac{\partial p}{\partial t})$. Depends on: none.
2. **HNN Architecture Module**: Construct the 3-layer, 200 hidden unit fully-connected neural network with `tanh` activations that takes $(q, p)$ inputs and outputs a scalar $H_\theta(q, p)$. Depends on: step 1.
3. **Gradient Loss Computation**: Implement the in-graph automatic differentiation to compute $\frac{\partial H_\theta}{\partial p}$ and $\frac{\partial H_\theta}{\partial q}$, then evaluate the $L_2$ loss according to Equation 3. Depends on: step 2.
4. **Optimization Loop**: Set up the Adam optimizer with learning rate $10^{-3}$, incorporate the warm-start phase, and execute the training loop over the training dataset. Depends on: step 3.
5. **Evaluation and Scaling**: Compute the final mean train loss over the training dataset across all instances, multiply the resulting scalar value by $10^2$, and assign it to `candidate_result`. Depends on: step 4.

## Assumptions

- A warm-start phase of 500 steps using Adam at learning rate $10^{-3}$ is used to stabilize the ill-conditioned gradient loss landscape of the neural network before final evaluation.
- The training set for the three-body problem utilizes the dataset configuration and data dimensions referenced in Appendix B.
- Batch size and exact training iterations follow the standard baseline setup unless specified otherwise in Appendix B.