## Equations / algorithm

1. **System & Data Generation (Task 4: Two-Body Problem)**:
   - Masses: $m_1 = m_2 = 1$, gravitational constant $g = 1$, reduced mass $\mu = \frac{m_1 m_2}{m_1 + m_2} = 0.5$, total mass $m_1 + m_2 = 2$.
   - Hamiltonian (Equation 6): 
     $$H = \frac{\|p_{CM}\|^2}{m_1 + m_2} + \frac{\|p_1\|^2 + \|p_2\|^2}{2\mu} + g \frac{m_1 m_2}{\|q_1 - q_2\|^2}$$ 
     Wait, note that the paper text writes $\|q_1 - q_2\|^2$ or standard gravity potential. Let's strictly follow Equation 6: $H = \frac{\|p_{CM}\|_2^2}{m_1+m_2} + \frac{\|p_1\|_2^2 + \|p_2\|_2^2}{2\mu} + g \frac{m_1 m_2}{\|q_1 - q_2\|_2^2}$.
   - Generate 1000 near-circular trajectories: initialize with center of mass zero, total momentum zero, radius $r = \|q_2 - q_1\| \in [0.5, 1.5]$, perfectly circular orbit velocities plus Gaussian noise scaled by $\sigma^2 = 0.05$.
   - Use 4th-order Runge-Kutta integration (`scipy.integrate.solve_ivp` with `tol=10^-9`) to find 200 trajectories of 50 observations each. Split 80/20% train/test over trajectories.

2. **Model Architecture**:
   - Fully-connected neural network with 3 layers, 200 hidden units, and `tanh` activations, parameterizing the scalar Hamiltonian $H_\theta(q, p)$, where input dimension is 8 (four $(q, p)$ pairs: $x_1, y_1, x_2, y_2, p_{x1}, p_{y1}, p_{x2}, p_{y2}$). Output is a single scalar $H_\theta$.

3. **Training Procedure**:
   - Optimizer: Adam with learning rate $10^{-3}$.
   - Batch size: 200 (total number of examples in the training set).
   - Epochs / Gradient steps: 10,000 gradient steps.
   - Weight decay: None used for Task 4 (or $0$).
   - Loss function (Equation 3): 
     $$\mathcal{L}_{HNN} = \left\| \frac{\partial H_\theta}{\polarity_p} - \frac{\partial q}{\partial t} \right\|_2^2 + \left\| \frac{\partial H_\theta}{\partial q} + \frac{\partial p}{\partial t} \right\|_2^2$$
     computed using in-graph automatic differentiation (gradients of model output $H_\theta$ w.r.t inputs $(q, p)$ compared against target time derivatives $\frac{\partial q}{\partial t}, \frac{\partial p}{\partial t}$). Note: Equation 2 gives $\frac{dq}{dt} = \frac{\partial H}{\partial p}$, $\frac{dp}{dt} = -\frac{\partial H}{\partial q}$, so $\frac{\partial H}{\partial p} - \frac{dq}{dt} = 0$ and $\frac{\partial H}{\partial q} + \frac{dp}{dt} = 0$.

4. **Evaluation Metric (HNN Test Loss)**:
   - Compute the mean squared error loss ($\mathcal{L}_{HNN}$) defined in Equation 3 over the test set.
   - Multiply the resulting test loss value by $10^9$.

## Build order

1. Implement the two-body true Hamiltonian simulator using `scipy.integrate.solve_ivp` with RK4 and tolerance $10^{-9}$, setting $m_1=1, m_2=1, g=1$, generating 200 trajectories of 50 observations each following the initialization rules (zero center of mass, zero total momentum, radius $r \in [0.5, 1.5]$, circular velocity + Gaussian noise $\sigma^2 = 0.05$). Depends on nothing.
2. Implement an 80/20 train/test split over the 200 trajectories (160 train, 40 test trajectories, each with 50 observations, total train samples = 8000). Depends on Step 1.
3. Build the Hamiltonian Neural Network (HNN) architecture: 3 linear layers, 200 hidden units each, `tanh` activations, taking 8-dimensional inputs $(q, p)$ and returning a scalar $H_\theta$. Depends on nothing.
4. Implement the custom HNN loss function (Equation 3) using automatic differentiation to compute $\frac{\partial H_\theta}{\partial p}$ and $\frac{\partial H_\theta}{\partial q}$ and compare them against target time derivatives. Depends on Step 3.
5. Train the HNN using the Adam optimizer (learning rate $10^{-3}$, batch size 200) for 10,000 gradient steps on the training set. Depends on Steps 2 and 4.
6. Evaluate the trained HNN on the test set by computing the mean test loss via Equation 3, multiply this scalar value by $10^9$, and write out the resulting scalar as `candidate_result`. Depends on Step 5.

## Assumptions

- None.