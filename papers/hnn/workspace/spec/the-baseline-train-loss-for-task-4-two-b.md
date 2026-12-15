## Equations / algorithm

1. **System Definition (Two-Body Problem)**:
   The Hamiltonian for the two-body problem with gravitational interaction is given by:
   $$H = \frac{|\mathbf{p}_{CM}|^2}{m_1 + m_2} + \frac{|\mathbf{p}_1|^2 + |\mathbf{p}_2|^2}{2\mu} + g \frac{m_1 m_2}{|q_1 - q_2|^2}$$
   where $\mu = \frac{m_1 m_2}{m_1 + m_2}$ is the reduced mass, $\mathbf{p}_{CM} = \mathbf{p}_1 + \mathbf{p}_2$ is the total momentum of the center of mass, $m_1 = m_2 = g = 1$, and positions/momenta are 2D vectors ($x, y$ coordinates and momenta for two bodies, yielding 8 state dimensions total).

2. **Dataset Generation**:
   - Generate 1000 near-circular, two-body trajectories.
   - Initial conditions: center of mass zero, total momentum zero, radius $r = \|\mathbf{q}_2 - \mathbf{q}_1\|$ sampled in the range $[0.5, 1.5]$.
   - Choose initial velocities that give perfectly circular orbits, then add Gaussian noise scaled by $\sigma^2 = 0.05$.
   - Integrate using fourth-order Runge-Kutta integration (`scipy.integrate.solve_ivp` with tolerance $10^{-9}$ or standard RK4 steps) to find 200 trajectories of 50 observations each. Note: Table 1 text mentions generating 1000 trajectories, but Section 4.1 specifies 200 trajectories of 50 observations each. Use 200 trajectories of 50 observations each.
   - Perform an 80/20% train/test split over trajectories (160 train trajectories, 40 test trajectories).

3. **Baseline Neural Network Training (Task 4)**:
   - Architecture: Fully-connected neural network with 3 layers, 200 hidden units per layer, and `tanh` activations.
   - Input: $(q, p)$ coordinates (8-dimensional vector).
   - Output: $(\partial q/\partial t, \partial p/\partial t)$ directly predicted by the network.
   - Optimization: Adam optimizer, learning rate $10^{-3}$, batch size equal to the batch size specified in Section 4.1 ($200$), trained for $10,000$ gradient steps.
   - Loss Function ($L_2$ training loss): Mean squared error between predicted time derivatives and target time derivatives (analytic or finite-difference time derivatives from the trajectory data).

## Build order

1. **Data Simulator**: Implement the two-body ODE equations of motion derived from Equation 6 and the RK4 integrator to generate the 200 trajectories of 50 observations each.
2. **Dataset Splitting**: Implement the 80/20 train/test split over the trajectory dimension to obtain training data (160 trajectories $\times$ 50 observations = 8000 samples).
3. **Baseline Network Architecture**: Construct the 3-layer fully-connected neural network with 200 hidden units and `tanh` activations taking an 8-dimensional input and outputting an 8-dimensional vector.
4. **Training Loop**: Set up the Adam optimizer with learning rate $10^{-3}$, batch size $200$, and train the baseline model for $10,000$ gradient steps using the $L_2$ loss on time derivatives.
5. **Evaluation Metric (Train Loss)**: Compute the mean squared error ($L_2$ train loss) over the training set, multiply the resulting scalar by $10^9$, and write out this exact scalar as `candidate_result`.

## Assumptions

- **Batch Size for Task 4**: Section 4.1 states "used a batch size of 200", while Section 3.1 states "batch size to be the total number of examples." We assume the explicit task-specific instruction of batch size 200 from Section 4.1 takes precedence.