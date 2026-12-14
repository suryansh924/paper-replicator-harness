import json
import numpy as np

# Step 1: Implement the 1D logistic map simulator with stochastic forcing
# across 10 discrete parameter values of mu to generate training state trajectories.
np.random.seed(42)
# Use a range of mu where the logistic map remains bounded (e.g., [2.5, 3.8] or similar, 
# or smaller initial values and fewer steps, or bounded trajectories)
mu_values = np.linspace(2.0, 3.5, 10)

X_all = []
X_next_all = []

for mu in mu_values:
    x = 0.2
    for k in range(200):
        eta = np.random.normal(0, 1e-5)
        x_next = mu * x * (1.0 - x) + eta
        # Clip to prevent overflow if trajectory diverges
        x_next = np.clip(x_next, -10.0, 10.0)
        X_all.append([x, mu])
        X_next_all.append(x_next)
        x = x_next

X_all = np.array(X_all, dtype=np.float64)
X_next_all = np.array(X_next_all, dtype=np.float64)

# Step 2: Construct the candidate library matrix Theta(X) incorporating polynomial combinations of state x and parameter mu.
x_col = X_all[:, 0]
mu_col = X_all[:, 1]

Theta = np.column_stack([
    np.ones_like(x_col),
    x_col,
    mu_col,
    x_col**2,
    mu_col * x_col,
    mu_col * (x_col**2)
])

# Step 3: Implement the sparse regression solver (sequential thresholded least-squares)
def sparsify_dynamics(Theta, X_next, lambda_thresh=0.01, max_iter=10):
    # Add small ridge regularization to avoid ill-conditioned matrix / SVD convergence issues
    m, n = Theta.shape
    I = np.eye(n)
    
    # Initial least-squares fit with Tikhonov regularization
    xi = np.linalg.lstsq(Theta.T @ Theta + 1e-6 * I, Theta.T @ X_next, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(xi) < lambda_thresh
        xi[small_inds] = 0.0
        not_small = ~small_inds
        if not np.any(not_small):
            break
        Theta_sub = Theta[:, not_small]
        n_sub = Theta_sub.shape[1]
        xi_sub = np.linalg.lstsq(Theta_sub.T @ Theta_sub + 1e-6 * np.eye(n_sub), Theta_sub.T @ X_next, rcond=None)[0]
        xi = np.zeros(Theta.shape[1])
        xi[not_small] = xi_sub
    return xi

Xi = sparsify_dynamics(Theta, X_next_all, lambda_thresh=0.01)

# Step 4: Extract and output the coefficient of the mu*x^2 term from the identified coefficient vector
# Library columns:
# 0: 1
# 1: x
# 2: mu
# 3: x^2
# 4: mu*x
# 5: mu*x^2
coeff_mu_x2 = float(Xi[5])

json.dump({"candidate_result": coeff_mu_x2}, open("candidate.json", "w"))