## Equations / algorithm

Task 3 (Real pendulum) uses position and momentum readings from a real pendulum dataset provided by Schmidt & Lipson (2009). The baseline model is a fully connected neural network that, given a vector input $(q, p)$, directly outputs the vector time derivative $(\frac{\partial q}{\partial t}, \frac{\partial p}{\partial t})$.

- **Model Architecture:** Three layers, 200 hidden units per layer, with $\tanh$ activation functions.
- **Optimizer:** Adam optimizer with a learning rate of $10^{-3}$.
- **Batch Size:** Set to the total number of examples in the training set (since the training set is small).
- **Weight Decay:** $10^{-4}$ as stated in Appendix A (note: section 3.1 states models were trained with learning rate $10^{-3}$ and Adam, and Appendix A specifies weight decay $10^{-4}$ for the first three tasks).
- **Training Schedule:** Trained for 2,000 gradient steps.
- **Train/Test Split:** The dataset consists of a single trajectory from a real pendulum. The first $4/5$ of the trajectory is used for training and the last $1/5$ for evaluation (test set).
- **Loss Function:** $L_2$ train loss, defined as the mean squared error between the predicted time derivatives $(\frac{\partial \hat{q}}{\partial t}, \frac{\partial \hat{p}}{\partial t})$ and the target time derivatives (computed via finite difference approximations where analytic derivatives are unavailable).
- **Target Value Formulation:** The baseline train loss is multiplied by $10^3$ to match the scaling convention used in Table 1.

## Build order

1. **Data Loading & Preprocessing:** Load the real pendulum dataset from Schmidt & Lipson (2009), consisting of position and momentum observations $(q, p)$. Compute finite difference approximations for time derivatives $(\frac{\partial q}{\partial t}, \frac{\partial p}{\partial t})$ to serve as targets.
2. **Train/Test Split:** Partition the trajectory by taking the first $4/5$ for training and the final $1/5$ for testing.
3. **Baseline Model Construction:** Build a fully-connected neural network with 3 layers, 200 hidden units per layer, and $\tanh$ activations, taking input $(q, p)$ and outputting $(\frac{\partial q}{\partial t}, \frac{\partial p}{\partial t})$ depends on step 1.
4. **Model Training:** Train the baseline neural network using the Adam optimizer with a learning rate of $10^{-3}$, weight decay of $10^{-4}$, batch size equal to the total number of training examples, for 2,000 gradient steps depends on step 2 and step 3.
5. **Loss Computation and Scaling:** Compute the final $L_2$ train loss over the training set and multiply the resulting scalar value by $10^3$ to produce the final scalar `candidate_result` depends on step 4.

## Assumptions

- The finite difference approximation for time derivatives uses standard central or forward differences across adjacent time steps in the raw trajectory data, as the paper does not specify the exact finite difference stencil.
- Weight decay of $10^{-4}$ (specified in Appendix A for the first three tasks) is applied via L2 regularization during Adam optimization.