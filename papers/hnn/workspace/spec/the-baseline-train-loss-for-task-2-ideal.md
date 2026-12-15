## Equations / algorithm

Task 2 (Ideal Pendulum) models a frictionless pendulum with Hamiltonian:
$$H = 2mgl(1 - \cos q) + \frac{l^2 p^2}{2m}$$

Parameters are set to $m = l = 1$ and $g = 3$. Initial coordinates are sampled with total energies in the range $[1.3, 2.3]$. Training and test sets consist of 25 trajectories each, with 30 observations per trajectory, where each observation is a concatenation of $(q, p)$, and Gaussian noise with standard deviation $\sigma^2 = 0.1$ is added to every data point.

The neural network model is an HNN (Hamiltonian Neural Network) consisting of 3 layers, 200 hidden units, and `tanh` activations. It estimates time derivatives via the symplectic gradient of a scalar Hamiltonian function $H_\theta(q, p)$:
$$\mathcal{L}_{HNN} = \left\| \frac{\partial H_\theta}{\partial p} - \frac{\partial q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_\theta}{\partial q} + \frac{\partial p}{\partial t} \right\|_2^2$$

Training is performed using the Adam optimizer with a learning rate of $10^{-3}$, weight decay of $10^{-4}$, and a batch size equal to the total number of examples (full batch over the training set). The model is trained for 2000 gradient steps.

The target number is the baseline train loss for Task 2 multiplied by $10^3$, which corresponds to the average $L_2$ training loss of the baseline neural network (which directly predicts $(\partial q/\partial t, \partial p/\partial t)$ from $(q, p)$) on Task 2.

## Build order

1. **Data Generation Module**: Implement the ideal pendulum simulation using $m = 1$, $l = 1$, $g = 3$, sampling initial coordinates in the energy range $[1.3, 2.3]$, integrating to generate 25 training trajectories of 30 observations each, and adding Gaussian noise with $\sigma^2 = 0.1$. Depends on no other modules.
2. **Baseline Neural Network Architecture**: Implement a fully connected neural network with 3 layers, 200 hidden units, and `tanh` activations that takes $(q, p)$ as input and outputs $(\partial q/\partial t, \partial p/\partial t)$. Depends on step 1.
3. **Training Loop**: Implement the training procedure using the Adam optimizer with learning rate $10^{-3}$, weight decay $10^{-4}$, batch size equal to the total training set size, and run for 2000 gradient steps on the baseline model using the training data from step 1. Depends on steps 1 and 2.
4. **Loss Evaluation and Scaling**: Compute the final training $L_2$ loss of the trained baseline network across the training dataset, multiply the resulting scalar value by $10^3$, and output this exact scalar as `candidate_result`. Depends on step 3.

## Assumptions

- Random seed for data generation and weight initialization is fixed to a default value (e.g., 0) since the paper does not specify a seed, ensuring reproducibility.