## Equations / algorithm

To produce the test loss for Task 3 (Real pendulum), we follow the baseline neural network training and evaluation setup described in Section 3 and Section 3.1.

1. **Model Architecture**: A fully-connected neural network with 3 layers, 200 hidden units per layer, and tanh activations. The input is a vector $(q, p)$ and the output is the direct prediction of time derivatives $(\frac{\partial q}{\partial t}, \frac{\partial p}{\partial t})$.
2. **Optimization**: 
   - Optimizer: Adam (`torch.optim.Adam`) with learning rate $10^{-3}$.
   - Weight decay: $10^{-4}$ (as specified in Appendix A for the first three tasks).
   - Batch size: Set equal to the total number of training examples (full batch), since training sets are small.
   - Training iterations: Exactly 2000 gradient steps.
3. **Data Partitioning (Task 3)**:
   - The dataset consists of a single trajectory from a real pendulum (from Schmidt & Lipson).
   - Use the first 4/5 of the trajectory for training and the last 1/5 for evaluation (test set).
4. **Loss Function**: Mean Squared Error ($L_2$ loss) between predicted time derivatives and target time derivatives (computed via finite difference approximations where analytic derivatives are unavailable).
5. **Evaluation Metric**: The test loss is the mean squared error evaluated on the held-out test set (the final 1/5 of the trajectory).