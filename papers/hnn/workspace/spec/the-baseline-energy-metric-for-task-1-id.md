## Equations / algorithm

1. **System & Data Generation (Task 1: Ideal Mass-Spring):**
   - Hamiltonian: $H = \frac{1}{2}kq^2 + \frac{p^2}{2m}$ with $k = 1$, $m = 1$.
   - Sample initial coordinates $(q_0, p_0)$ such that total energies $H(q_0, p_0)$ are uniformly distributed in $[0.2, 1]$.
   - Construct training and test sets of 25 trajectories each. Each trajectory contains 30 observations, where each observation is a concatenation of $(q, p)$.
   - Add Gaussian noise with standard deviation $\sigma^2 = 0.1$ (meaning variance $\sigma^2 = 0.1$, i.e., standard deviation $\sigma = \sqrt{0.1}$) to every data point.

2. **Baseline Model vs. Hamiltonian Neural Network (HNN):**
   - Architecture: 3 fully-connected layers, 200 hidden units, `tanh` activations.
   - Baseline NN: Maps input $(q, p)$ directly to $(\frac{\partial q}{\partial t}, \frac{\partial p}{\partial t})$.
   - Hamiltonian NN: Parameterizes $H_\theta(q, p)$. Computes in-graph derivatives with respect to inputs: $\frac{\partial H_\theta}{\partial p}$ and $\frac{\partial H_\theta}{\partial q}$, then forms the vector field via Equation 2 ($\frac{dq}{dt} = \frac{\partial H}{\partial p}$, $\frac{dp}{dt} = -\frac{\partial H}{\partial q}$).
   - HNN Loss (Equation 3): $\mathcal{L}_{HNN} = \left\| \frac{\partial H_\theta}{\partial p} - \frac{\partial q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_\theta}{\partial q} + \frac{\partial p}{\partial t} \right\|_2^2$.

3. **Training Procedure:**
   - Optimizer: Adam with learning rate $10^{-3}$.
   - Batch size: Total number of training examples (full batch, since training sets are small).
   - Weight decay: $10^{-4}$ on the first three tasks.
   - Epochs / Gradient steps: 2000 gradient steps.

4. **Evaluation (Energy Metric):**
   - To determine the baseline energy metric for Task 1, integrate the baseline model according to Equation 1 starting from a random test point using the fourth-order Runge-Kutta integrator in `scipy.integrate.solve_ivp` with error tolerance set to $10^{-9}$.
   - Compute the Mean Squared Error (MSE) between the true and predicted total energies over the integrated trajectory. Multiply the resulting value by $10^3$.

## Build order

1. **Data Simulator:** Implement the ideal mass-spring trajectory generator using the specified Hamiltonian ($k=1, m=1$), uniform energy sampling in $[0.2, 1]$, 25 trajectories of 30 observations, and Gaussian noise addition ($\sigma^2 = 0.1$). Depends on nothing.
2. **Baseline Model Architecture:** Build the 3-layer fully-connected neural network with 200 hidden units and `tanh` activations that takes $(q, p)$ and predicts $(\frac{\partial q}{\partial t}, \frac{\partial p}{\partial t})$. Depends on Step 1.
3. **Baseline Training Loop:** Implement the Adam optimizer training loop (learning rate $10^{-3}$, batch size equal to total dataset size, weight decay $10^{-4}$, 2000 gradient steps) to train the baseline network. Depends on Step 2.
4. **Integration & Energy Metric Evaluation:** Implement the evaluation pipeline using `scipy.integrate.solve_ivp` (RK4, tolerance $10^{-9}$) starting from random test points, compute the MSE between true and predicted total energies over time, and multiply by $10^3$. Depends on Step 3.
5. **Candidate Result Generation:** Execute the full pipeline for Task 1 Baseline to compute and output the exact scalar value named `candidate_result`: the baseline energy metric for Task 1 (Ideal mass-spring) multiplied by $10^3$. Depends on Step 4.

## Assumptions

- It is assumed that "Gaussian noise with standard deviation $\sigma^2 = 0.1$ phrasing in the paper means the noise distribution has variance $\sigma^2 = 0.1$ (or standard deviation $\sqrt{0.1}$), interpreted as standard deviation parameter in normal noise generation routines.