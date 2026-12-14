import json
import numpy as np

# Step 1: Simulate the 1D logistic map with stochastic forcing across 10 discrete parameter values of mu
# Use values of mu in a stable range (e.g., [2.5, 3.5] or smaller noise) to avoid overflow during simulation.
np.random.seed(42)
mu_values = np.linspace(2.0, 3.5, 10)
n_steps = 2000
X_list = []
X_next_list = []
Mu_list = []

for mu in mu_values:
    x = 0.2 * np.ones(n_steps)
    eta = 1e-4 * np.random.randn(n_steps)
    for k in range(n_steps - 1):
        x[k+1] = mu * x[k] * (1.0 - x[k]) + eta[k]
        # Clip to prevent numerical overflow if transients diverge
        if not np.isfinite(x[k+1]) or abs(x[k+1]) > 1e4:
            x[k+1] = 0.0
    # Collect state transitions: x_k to x_{k+1} along with mu, discarding initial transient
    for k in range(100, n_steps - 1):
        X_list.append([x[k], mu])
        X_next_list.append(x[k+1])

X_data = np.array(X_list)          # columns: [x, mu]
X_prime = np.array(X_next_list)    # target: x_{k+1}

x_col = X_data[:, 0]
mu_col = X_data[:, 1]

# Step 2: Build the candidate library construction function Theta(X)
theta_list = [
    np.ones_like(x_col),
    x_col,
    mu_col,
    x_col**2,
    x_col * mu_col,
    x_col**2 * mu_col,
    mu_col**2,
    x_col * mu_col**2,
    x_col**2 * mu_col**2
]
Theta = np.column_stack(theta_list)

# Clean any potential NaNs or infs in Theta and X_prime
valid_indices = np.isfinite(X_prime) & np.all(np.isfinite(Theta), axis=1)
Theta = Theta[valid_indices]
X_prime = X_prime[valid_indices]

# Step 3: Implement sparse regression solver (sequential thresholded least-squares)
def sparsify_dynamics(Theta, X_prime, lambda_val):
    xi = np.linalg.lstsq(Theta, X_prime, rcond=None)[0]
    n_features = Theta.shape[1]
    for _ in range(10):
        small_inds = np.abs(xi) < lambda_val
        xi[small_inds] = 0.0
        for ind in range(n_features):
            big_inds = ~small_inds
            if np.sum(big_inds) == 0:
                continue
            xi[big_inds] = np.linalg.lstsq(Theta[:, big_inds], X_prime, rcond=None)[0]
    return xi

lambda_val = 0.05
Xi = sparsify_dynamics(Theta, X_prime, lambda_val)

# Step 4: Extract the recovered coefficient of the mu*x^2 term
# Index 5 corresponds to x_col**2 * mu_col (which represents mu * x^2)
candidate_result = float(Xi[5])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))