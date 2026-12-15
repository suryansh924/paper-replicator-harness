## Equations / algorithm

1. **Data Partitioning (Task 3: Real Pendulum):**
   The dataset from Schmidt & Lipson (35) consists of a single trajectory of position and momentum readings $(q, p)$ from a real pendulum. Partition this single trajectory into a training set using the first 4/5 of the observations and a test set using the final 1/5 of the observations, as detailed in Appendix A.

2. **Model Architecture:**
   Construct a fully-connected neural network representing the Hamiltonian function $H_\theta(q, p)$ with 3 layers, 200 hidden units per layer, and `tanh` activations.

3. **HNN Loss Function:**
   The Hamiltonian Neural Network loss is computed via the $L_2$ error between the gradients of the parametric Hamiltonian $H_\theta$ and the target time derivatives ($\frac{\partial q}{\partial t}$, $\frac{\partial p}{\partial t}$):
   $$\mathcal{L}_{HNN} = \left\| \frac{\partial H_\theta}{\partial p} - \frac{\partial q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_\theta}{\partial q} + \frac{\partial p}{\partial t} \right\|_2^2$$

4. **Optimization Schedule:**
   - Optimizer: Adam (Kingma & Ba, 2010) with learning rate $\alpha = 10^{-3}$ and weight decay of $10^{-4}$ (Section 3.1 & Appendix A).
   - Batch size: Equal to the total number of examples in the training set (since the training set is small).
   - Training duration: Exactly 2000 gradient steps.

5. **Evaluation Metric:**
   After training, compute the $L_2$ train loss over the training dataset by averaging $\mathcal{L}_{HNN}$ across all training examples, and multiply the resulting scalar value by $10^3$.

## Build order

1. **Dataset Loading and Splitting module:** Implement the loading of the real pendulum trajectory data and apply the 4/5 train and 1/5 test split specified in Appendix A.
2. **HNN Architecture module:** Build the 3-layer fully-connected neural network with 200 hidden units and `tanh` activations to parameterize $H_\theta(q, p)$, ensuring automatic differentiation is enabled to compute first-order gradients with respect to inputs $(q, p)$.
3. **Loss and Optimization module:** Implement the $\mathcal{L}_{HNN}$ loss function combining the partial derivative residuals, configure the Adam optimizer with learning rate $10^{-3}$ and weight decay $10^{-4}$, and execute the full-batch training loop for 2000 gradient steps.
4. **Evaluation and Scaling module:** Compute the final mean $L_2$ train loss over the training set using the trained model parameters, multiply the resulting scalar by $10^3$, and write out this exact scalar as `candidate_result`.

## Assumptions

- **Weight Decay Parameter:** Assumed $10^{-4}$ weight decay is applied during training for Task 3 based on the general statement in Appendix A ("We used weight decay of $10^{-4}$ on the first three tasks").
- **Loss Aggregation:** Assumed the reported train loss is the mean (rather than sum) of $\mathcal{L}_{HNN}$ across all training examples, standard for neural network loss reporting.