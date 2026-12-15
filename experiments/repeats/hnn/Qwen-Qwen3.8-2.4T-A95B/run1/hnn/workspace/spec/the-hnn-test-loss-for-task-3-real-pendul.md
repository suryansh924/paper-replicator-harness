## Equations / algorithm

### Model architecture
A fully-connected neural network with **3 layers** (input layer, one hidden layer, output layer), **200 hidden units**, and **tanh** activations. The input is a 2-dimensional vector $(q, p)$ and the output is a single scalar $H_\theta(q,p)$.

### HNN loss (Equation 3)
Given a batch of observations $\{(q_i, p_i, \dot{q}_i, \dot{p}_i)\}$, the loss is:
$$L_{\text{HNN}} = \left\|\frac{\partial H_\theta}{\partial p} - \dot{q}\right\|^2 + \left\|\frac{\partial H_\theta}{\partial q} + \dot{p}\right\|^2$$
where the partial derivatives are computed via automatic differentiation through the network.

### Data: Task 3 – Real Pendulum
- Source: the single-trajectory real pendulum dataset from Schmidt & Lipson (2009), *Science* 324(5923):81–85. The dataset is publicly available (e.g., via the Eureqa/Science supplementary materials or the HNN GitHub repo `github.com/greydanus/hamiltonian-nn`).
- The dataset consists of one trajectory of $(q, p)$ readings from a physical pendulum with slight friction.
- **Train/test split**: the first 4/5 of the trajectory (in time order) is the training set; the last 1/5 is the test set. (Appendix A explicitly describes this split.)
- Time derivatives $\dot{q}$ and $\dot{p}$ are computed via **finite-difference approximation** (the paper states: "Where possible, we used analytic time derivatives as the targets. Otherwise, we calculated finite difference approximations." For real data, analytic derivatives are unavailable).

### Training procedure
- **Optimizer**: Adam with learning rate $10^{-3}$.
- **Batch size**: full batch (all training examples per step), since the training set is small.
- **Number of gradient steps**: 2000.
- **Weight decay**: $10^{-4}$ (Appendix A: "We used weight decay of $10^{-4}$ on the first three tasks.").
- **Training schedule**: Because the paper specifies Adam for 2000 steps (a first-order optimizer with a fixed step count, not L-BFGS iterated to convergence), no warm-start / second-order phase is needed. Train for exactly 2000 Adam steps at lr = 1e-3 with weight decay 1e-4, full batch.

### Evaluation metric: L2 test loss
After training, compute the HNN loss (Equation 3) on the **test set** (last 1/5 of the trajectory). This is the mean squared error over all test points:
$$L_{\text{test}} = \frac{1}{N_{\text{test}}} \sum_{i \in \text{test}} \left[\left(\frac{\partial H_\theta}{\partial p_i} - \dot{q}_i\right)^2 + \left(\frac{\partial H_\theta}{\partial q_i} + \dot{p}_i\right)^2\right]$$
The reported quantity in Table 1 is $L_{\text{test}} \times 10^3$.

### Reporting
Table 1 reports mean ± standard deviation over multiple random seeds. The target value is the mean of $L_{\text{test}} \times 10^3$ across seeds.

## Build order

1. **Obtain the real pendulum dataset.** Download or reconstruct the single-trajectory $(q, p)$ time-series from Schmidt & Lipson (2009). The HNN authors' GitHub repository (`github.com/greydanus/hamiltonian-nn`) should contain or reference this data. Verify the trajectory length and that it represents a damped pendulum. *Dependency: none.*

2. **Compute finite-difference time derivatives.** From the $(q, p)$ trajectory, compute $\dot{q}$ and $\dot{p}$ at each interior time point using a finite-difference scheme (central differences for interior points, forward/backward for endpoints). The exact $\Delta t$ between observations must be inferred from the data timestamps or assumed uniform. *Dependency: Step 1 (raw trajectory).*

3. **Split into train and test sets.** Assign the first 4/5 of the time-ordered data points to the training set and the last 1/5 to the test set. *Dependency: Step 2 (derivatives must be computed before splitting so that boundary points at the split are handled consistently).*

4. **Implement the HNN model.** Build a 3-layer fully-connected network: input dim 2 → hidden dim 200 (tanh) → output dim 1. The forward pass outputs $H_\theta(q,p)$. Use automatic differentiation (e.g., `torch.autograd.grad`) to compute $\partial H/\partial q$ and $\partial H/\partial p$. *Dependency: none architecturally, but will be trained on Step 3 data.*

5. **Implement the HNN loss.** Compute Equation 3 as the mean over the batch: $\text{mean}\left[(\partial H/\partial p - \dot{q})^2 + (\partial H/\partial q + \dot{p})^2\right]$. Add L2 weight decay $10^{-4}$ on all network parameters. *Dependency: Step 4 (model) and Step 3 (data with derivatives).*

6. **Train the model.** Use Adam optimizer with lr = $10^{-3}$, full-batch training, for exactly 2000 gradient steps. Repeat for multiple random seeds (the paper reports mean ± std, suggesting ~10 seeds). *Dependency: Step 5 (loss function).*

7. **Evaluate on the test set.** After training, compute the HNN loss (Equation 3, without weight decay) on the test set (last 1/5 of trajectory). This gives $L_{\text{test}}$. *Dependency: Step 6 (trained model) and Step 3 (test split).*

8. **Compute and report `candidate_result`.** Multiply the test loss by $10^3$: `candidate_result = L_test * 1000`. If multiple seeds are run, report the **mean** of $L_{\text{test}} \times 10^3$ across seeds. This scalar is the HNN test loss for Task 3 (Real pendulum) expressed in units of $10^{-3}$, i.e., the value that appears in the "HNN / Test loss" column of Table 1, row "3: Real pendulum". *Dependency: Step 7.*

## Assumptions

- **Finite-difference scheme**: The paper does not specify whether central, forward, or backward differences are used, nor the exact stencil width. We assume **central differences** for interior points: $\dot{q}_i \approx (q_{i+1} - q_{i-1})/(2\Delta t)$, with forward/backward differences at the trajectory endpoints.
- **Time step $\Delta t$**: The paper does not state the sampling interval of the real pendulum data. We assume it is uniform and can be read from the dataset's time column. If unavailable, we assume $\Delta t = 1$ in the data's native time units.
- **Number of random seeds**: The paper reports mean ± std but does not state how many seeds. We assume **10 seeds**, consistent with the ± notation and common practice.
- **Weight decay implementation**: We assume standard L2 regularization added to the loss (i.e., $\lambda \sum w^2$ with $\lambda = 10^{-4}$), not decoupled weight decay (AdamW).
- **Loss reduction**: We assume the loss is the **mean** over all test points (not the sum), consistent with standard PyTorch `MSELoss(reduction='mean')` and the small magnitudes reported.
- **Dataset provenance**: We assume the real pendulum data is the same dataset used in Schmidt & Lipson (2009) and available through the HNN authors' code repository. The exact number of data points is not stated in the paper.
- **No noise added**: Unlike Tasks 1 and 2, the paper does not mention adding synthetic noise to Task 3 data (it is already noisy real data). We assume no additional noise is injected.
- **Train/test split boundary**: We assume the split is done on data-point index (first 80% of points for train, last 20% for test), not on a time-value threshold.