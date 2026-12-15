## Equations / algorithm

1. **System Definition (Task 1: Ideal Mass-Spring)**:
   - Hamiltonian: $H = \frac{1}{2}kq^2 + \frac{p^2}{2m}$ with $k = m = 1$.
   - Initial coordinates $(q_0, p_0)$ sampled with total energies uniformly distributed in $[0.2, 1]$.
   - Trajectories: 25 training trajectories and 25 test trajectories. Each trajectory contains 30 observations, where each observation is a concatenated vector $(q, p)$ of shape $(2,)$.
   - Noise: Add Gaussian noise with standard deviation $\sigma^2 = 0.1$ (variance $0.1$, i.e., standard deviation $\sqrt{0.1}$) to every data point.

2. **Baseline Neural Network Architecture & Training**:
   - Architecture: Fully-connected neural network with 3 layers, 200 hidden units, and `tanh` activations.
   - Input: $(q, p)$ vector. Output: $(\frac{\partial q}{\partial t}, \frac{\partial p}{\partial t})$ directly.
   - Optimizer: Adam optimizer with learning rate $10^{-3}$. Weight decay of $10^{-4}$.
   - Batch size: Total number of training examples (batch size equal to dataset size).
   - Training duration: 2000 gradient steps.

3. **Loss Function (Baseline Test Loss)**:
   - The baseline test loss is the mean squared error (or $L_2$ loss) between the network's predicted time derivatives and the target time derivatives evaluated on the test set:
     $$\mathcal{L}_{\text{baseline}} = \left\| \text{NN}_{\text{baseline}}(q, p) - \left(\frac{\partial q}{\partial t}, \frac{\partial p}{\partial t}\right) \right\|_2^2$$
   - Scaled by $10^3$ as reported in Table 1 ("All values are multiplied by $10^3$ unless noted otherwise").

## Build order

1. **Data Generation Component**: Implement the ideal mass-spring trajectory simulator using the analytical equations of motion (or Runge-Kutta integration) with $k=m=1$, sampling initial conditions for total energy in $[0.2, 1]$, generating 25 training and 25 test trajectories of 30 observations each, and adding Gaussian noise with $\sigma = \sqrt{0.1}$.
2. **Baseline Neural Network Component**: Construct the 3-layer fully-connected network with 200 hidden units and `tanh` activations that takes $(q, p)$ as input and outputs a 2D vector.
3. **Training Component**: Implement the training loop using the Adam optimizer (learning rate $10^{-3}$, weight decay $10^{-4}$), batch size equal to total training examples, trained for 2000 gradient steps on the training set.
4. **Evaluation Component**: Compute the test loss ($\mathcal{L}_2$ test loss) on the 25 test trajectories by comparing predicted derivatives against the ground-truth analytic derivatives.
5. **Final Output Step**: Multiply the resulting baseline test loss scalar by $10^3$ and write it out as `candidate_result`.

## Assumptions

- It is assumed that the analytical time derivatives are used as targets for the baseline model as specified in Section 3.1 ("Where possible, we used analytic time derivatives as the targets").
- It is assumed that the test loss reported in Table 1 represents the mean $L_2$ loss across the test set evaluated after 2000 gradient steps.