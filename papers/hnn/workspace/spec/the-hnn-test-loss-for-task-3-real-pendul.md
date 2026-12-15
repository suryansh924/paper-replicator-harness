## Equations / algorithm

1. **Task Setup & Data**: Task 3 models a real pendulum using data from Schmidt & Lipson (2009). The dataset consists of a single trajectory of position and momentum readings $(q, p)$. The training set uses the first $4/5$ of the trajectory, and the test set uses the remaining $1/5$.
2. **Model Architecture**: The Hamiltonian Neural Network (HNN) uses a fully connected neural network $H_	heta(q, p)$ with 3 layers, 200 hidden units, and $\tanh$ activations, taking input $(q, p)$ and outputting a scalar energy value.
3. **Forward Pass & Loss**: The HNN computes the symplectic gradient using in-graph automatic differentiation: $\frac{\partial H_\theta}{\partial p}$ and $\frac{\partial H_\theta}{\partial q}$. The loss function is the $L_2$ loss between the predicted time derivatives and the target finite-difference time derivatives $(\frac{\partial q}{\partial t}, \frac{\partial p}{\partial t})$:
   $$\mathcal{L}_{HNN} = \left\| \frac{\partial H_\theta}{\partial p} - \frac{\partial q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_\theta}{\partial q} + \frac{\partial p}{\partial t} \right\|_2^2$$
4. **Optimization**: Trained using the Adam optimizer with a learning rate of $10^{-3}$, weight decay of $10^{-4}$, batch size equal to the total number of training examples (full batch over the training subset), and trained for 2000 gradient steps.
5. **Evaluation**: Evaluated on the test set. The test loss is computed by averaging $\mathcal{L}_{HNN}$ over all test set data points, and the reported table value is multiplied by $10^3$.

## Build order

1. **Data Loading and Splitting**: Load the real pendulum trajectory data from Schmidt & Lipson (2009), compute finite-difference approximations for time derivatives $(\frac{\partial q}{\partial t}, \frac{\partial p}{\partial t})$, and split into training (first $4/5$) and test (last $1/5$) sets.
2. **HNN Model Definition**: Implement the 3-layer fully connected neural network with 200 hidden units and $\tanh$ activations that computes $H_\theta(q, p)$, and construct the symplectic gradient outputs $(\frac{\partial H_\theta}{\partial p}, - \frac{\partial H_\theta}{\partial q})$.
3. **Training Loop**: Initialize the Adam optimizer with learning rate $10^{-3}$ and weight decay $10^{-4}$. Train the HNN on the training split using full-batch gradient descent for 2000 steps with the $L_2$ loss defined in Equation 3.
4. **Test Loss Evaluation**: Evaluate the trained HNN on the test set by computing the mean $L_2$ loss over all test samples.
5. **Final Scalar Output**: Multiply the computed test loss value by $10^3$ and output this exact scalar as `candidate_result`.

## Assumptions

- **Finite Difference Computation**: Assumes standard central or forward/backward finite differences were used on the raw $(q, p)$ trajectory to obtain target time derivatives $(\frac{\partial q}{\partial t}, \frac{\partial p}{\partial t})$.