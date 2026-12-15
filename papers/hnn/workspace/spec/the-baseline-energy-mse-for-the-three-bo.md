## Equations / algorithm

1. **System & Data Generation (Three-Body Problem)**:
   - Coordinates consist of three bodies, requiring position and momentum pairs for each. Specifically, position vectors $\mathbf{q}_i = (x_i, y_i)$ and momentum vectors $\mathbf{p}_i = (p_{x,i}, p_{y,i})$ for $i \in \{1, 2, 3\}$.
   - Hamiltonian for the $N$-body problem (extended to three bodies similarly to the two-body Hamiltonian in Equation 6):
     $$\mathcal{H} = \sum_{i=1}^{3} \frac{|\mathbf{p}_i|^2}{2m_i} + g \sum_{i < j} \frac{m_i m_j}{|\mathbf{q}_i - \mathbf{q}_j|}$$
   - Set masses $m_1 = m_2 = m_3 = 1$ and gravitational constant $g = 1$.
   - Integrate the true Hamiltonian using a fourth-order Runge-Kutta integrator (`scipy.integrate.solve_ivp`) with error tolerance $10^{-9}$ to generate trajectories.

2. **Baseline Neural Network Architecture & Training**:
   - Architecture: Fully-connected neural network with 3 layers, 200 hidden units per layer, and `tanh` activations.
   - Given vector input $(\mathbf{q}, \mathbf{p})$, the baseline model directly outputs the time derivatives $(\frac{\partial \mathbf{q}}{\partial t}, \frac{\partial \mathbf{p}}{\partial t})$.
   - Optimizer: Adam optimizer with learning rate $10^{-3}$.
   - Training configuration: Trained for 2000 gradient steps. Batch size equals the total number of training examples.
   - Weight decay: $10^{-4}$ (following the general training details in Appendix A for Tasks 1-3; note that Task 4/Appendix B experiments mention setting weight decay to 0 or $10^{-4}$ without significant change, so $10^{-4}$ or $0$ is applied consistently with Section 3/Appendix A defaults).

3. **Evaluation Metrics (Energy MSE)**:
   - To compute the energy Mean Squared Error (MSE) for the baseline model, integrate the baseline model's predicted dynamics according to Equation 1 starting from a random test point over time.
   - Compute the mean squared error between the true total energy trajectory and the baseline model's predicted/integrated total energy trajectory over time.
   - Multiply the resulting energy MSE value by $10^2$ as specified in Table 2 format.

## Build order

1. Implement the three-body physical simulation environment, including the Hamiltonian function, equations of motion via symplectic gradients, and the `scipy.integrate.solve_ivp` wrapper with tolerance $10^{-9}$ to generate and load trajectory datasets.
2. Construct the baseline neural network architecture (3 layers, 200 hidden units, `tanh` activations) taking state vectors $(\mathbf{q}, \mathbf{p})$ as input and outputting time derivatives $(\frac{\partial \mathbf{q}}{\partial t}, \frac{\partial \mathbf{p}}{\partial t})$.
3. Implement the training loop using the Adam optimizer (learning rate $10^{-3}$, batch size equal to dataset size, weight decay $10^{-4}$, trained for 2000 gradient steps).
4. Implement the evaluation pipeline that integrates the trained baseline model's dynamics over test trajectories using `scipy.integrate.solve_ivp` (tolerance $10^{-9}$), computes the total energy along the predicted trajectory, and calculates the Mean Squared Error (MSE) against the ground truth energy.
5. Execute the evaluation pipeline for the baseline model on the three-body problem task and write out the resulting scalar value multiplied by $10^2$ (corresponding to the baseline Energy MSE entry in Table 2 for the three body problem) as `candidate_result`.

## Assumptions

- Weight decay for the baseline model on the three-body problem follows the default value of $10^{-4}$ specified in Appendix A for the main tasks, as Appendix B does not mandate a different value for the three-body baseline.