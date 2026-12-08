## Equations / algorithm

1. **Governing Equation (Continuous-time Burgers' Equation)**:
   $$u_t + u u_x - \frac{0.01}{\pi} u_{xx} = 0, \quad x \in [-1, 1], \quad t \in [0, 1]$$
   with initial condition $u(0, x) = -\sin(\pi x)$ and Dirichlet boundary conditions $u(t, -1) = u(t, 1) = 0$.

2. **Physics-Informed Residual Definition**:
   $$f(t, x) := u_t + u u_x - \frac{0.01}{\pi} u_{xx}$$

3. **Loss Function**:
   $$\text{MSE} = \text{MSE}_u + \text{MSE}_f$$
   where:
   $$\text{MSE}_u = \frac{1}{N_u} \sum_{i=1}^{N_u} |u(t_u^i, x_u^i) - u^i|^2$$
   $$\text{MSE}_f = \frac{1}{N_f} \sum_{i=1}^{N_f} |f(t_f^i, x_f^i)|^2$$

4. **Data and Collocation Configuration**:
   - $N_u = 100$ randomly distributed initial and boundary training data points.
   - $N_f = 10000$ collocation points generated using a Latin Hypercube Sampling strategy in $[-1, 1] \times [0, 1]$.

5. **Neural Network Architecture**:
   - 9-layer deep neural network (1 input layer with coordinates $(t, x)$, 7 hidden layers, 1 output layer with scalar $u$).
   - Each hidden layer contains 20 neurons.
   - Activation function: Hyperbolic tangent ($\tanh$).

6. **Optimization Schedule**:
   - **Warm-start phase**: 5,000 steps of Adam optimizer with learning rate $1.0 \times 10^{-3}$ to escape initial saddle points and plateaus.
   - **Convergence phase**: Full-batch L-BFGS-B optimizer iterated until gradient tolerance $\le 1.0 \times 10^{-8}$ or a maximum of 50,000 iterations.

7. **Evaluation Metric**:
   - Relative $L_2$-norm prediction error evaluated against the high-resolution reference / analytical solution $u(t, x)$:
     $$\text{Error} = \frac{\sqrt{\sum_j |u_{\text{exact}}(t_j, x_j) - u_{\text{pred}}(t_j, x_j)|^2}}{\sqrt{\sum_j |u_{\text{exact}}(t_j, x_j)|^2}}$$
     Target value: $0.00067$ ($6.7 \times 10^{-4}$). 

## Build order

1. **Data & Collocation Generator**: Implement Latin Hypercube Sampling to generate $N_f = 10000$ collocation points in $[-1, 1] \times [0, 1]$, and sample $N_u = 100$ initial/boundary training data points from the analytical/reference solution. Depends on no prior steps.
2. **Neural Network Architecture**: Construct the 9-layer feedforward neural network with 20 neurons per hidden layer and $\tanh$ activation. Depends on Step 1.
3. **Automatic Differentiation & Loss Function**: Implement automatic differentiation ($\text{tf.gradients}$ or equivalent) to compute $u_t$, $u_x$, $u_{xx}$, construct $f(t, x)$, and assemble $\text{MSE}_u + \text{MSE}_f$. Depends on Step 2.
4. **Optimization Pipeline**: Implement the two-phase training schedule (Adam warm-start followed by L-BFGS-B optimization to convergence). Depends on Step 3.
5. **Evaluation & Metric Computation**: Implement the relative $L_2$-norm error calculation against the reference solution over a dense evaluation grid to verify the target value of $0.00067$. Depends on Step 4.

## Assumptions

- **Optimization schedule and warm-start**: The paper specifies L-BFGS for optimization but does not provide an explicit initialization/warm-start protocol. We assume a 5,000-step Adam warm-start at learning rate $1.0 \times 10^{-3}$ followed by L-BFGS-B convergence. This is standard practice for stabilizing stiff PDE-residual loss landscapes in PINNs and avoids early stagnation.
- **Random seed for Latin Hypercube Sampling**: The exact pseudo-random seed used for generating the $N_u = 100$ data points and $N_f = 10000$ Latin Hypercube collocation points is not specified in the text. We assume a default random seed (e.g., `seed = 42`), which is standard when reproducing stochastic initializations in benchmarks.