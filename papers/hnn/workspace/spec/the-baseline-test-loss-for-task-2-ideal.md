## Equations / algorithm

Task 2: Ideal Pendulum
1. System Hamiltonian:
$$H = 2mgl(1 - \cos q) + \frac{l^2 p^2}{2m}$$
Parameters: set $m = l = 1$, gravitational constant $g = 3$.
Initial coordinates $(q, p)$ are sampled with total energies in the range $[1.3, 2.3]$.

2. Dataset Construction:
- Construct training and test sets of 25 trajectories each.
- Each trajectory has 30 observations; each observation is a concatenation of $(q, p)$.
- Add Gaussian noise with standard deviation $\sigma^2 = 0.1$ to every data point.
- Use analytic time derivatives as targets:
$$\frac{dq}{dt} = \frac{\partial H}{\partial p}, \quad \frac{dp}{dt} = -\frac{\partial H}{\partial q}$$

3. Model Architecture and Training:
- Baseline Neural Network: 3 layers, 200 hidden units, tanh activations, taking vector input $(q, p)$ and outputting $(\frac{dq}{dt}, \frac{dp}{dt})$.
- Optimizer: Adam optimizer with learning rate $10^{-3}$.
- Batch size: total number of examples (batch size = $25 \times 30 = 750$).
- Weight decay: $10^{-4}$ (as noted in Appendix A for the first three tasks).
- Training duration: 2000 gradient steps.

4. Evaluation Loss:
- $L_2$ test loss computed over the test set.
- Multiply the resulting test loss value by $10^3$ to match Table 1 reporting format.

## Build order

1. Implement data generation for the ideal pendulum: sample initial states in the specified energy range $[1.3, 2.3]$ using Hamiltonian parameters $m=1, l=1, g=3$, integrate or analytically compute trajectories of 30 observations, and add Gaussian noise with $\sigma^2 = 0.1$. Depends on nothing.
2. Construct the baseline neural network architecture with 3 layers, 200 hidden units, and tanh activations. Depends on step 1.
3. Implement the training loop using the Adam optimizer with learning rate $10^{-3}$, batch size equal to total examples (750), and weight decay of $10^{-4}$, training for 2000 gradient steps on the training set. Depends on step 2.
4. Compute the $L_2$ test loss of the trained baseline model on the test set, multiply the final scalar test loss value by $10^3$, and assign this single scalar to `candidate_result`. Depends on step 3.

## Assumptions

- It is assumed that sampling initial coordinates with total energies in $[1.3, 2.3]$ uses uniform random sampling over the energy range and then inverts the Hamiltonian or uses equivalent standard physics initialization routines to obtain $(q, p)$ pairs.