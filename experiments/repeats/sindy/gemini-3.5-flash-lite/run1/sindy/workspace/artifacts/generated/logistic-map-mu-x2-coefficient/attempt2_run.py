import json
import numpy as np

# Step 1: Simulate time-series trajectories of the stochastically forced logistic map
# across 10 discrete parameter values of mu.
np.random.seed(42)

mu_values = np.linspace(3.0, 3.8, 10)
n_steps = 2000
x_init_count = 10

X_list = []
X_prime_list = []

for mu in mu_values:
    for _ in range(x_init_count):
        # Initial condition away from boundaries to prevent trivial collapse
        x = np.random.uniform(0.2, 0.8)
        trajectory = [x]
        for _ in range(n_steps):
            # Very small stochastic forcing
            eta = np.random.normal(0, 1e-5)
            x_next = mu * x * (1.0 - x) + eta
            trajectory.append(x_next)
        
        # Collect pairs (x_k, mu) -> x_{k+1}
        for k in range(n_steps):
            xk = trajectory[k]
            x_next = trajectory[k+1]
            X_list.append([xk, mu])
            X_prime_list.append([x_next])

# Step 2: Construct data matrices X and X'
X = np.array(X_list)          # shape: (N, 2), columns: [x, mu]
X_prime = np.array(X_prime_list)  # shape: (N, 1), column: [x_next]

# Step 3: Build candidate library matrix Theta(X, mu) up to quadratic/cubic order
# Features: 1, x, mu, x^2, x*mu, mu^2, x^3, x^2*mu, x*mu^2, mu^3
x_col = X[:, 0:1]
mu_col = X[:, 1:2]

theta_cols = [
    np.ones_like(x_col),
    x_col,
    mu_col,
    x_col**2,
    x_col * mu_col,
    mu_col**2,
    x_col**3,
    (x_col**2) * mu_col,
    x_col * (mu_col**2),
    mu_col**3
]
Theta = np.hstack(theta_cols)

# Step 4: Perform sparse regression (sequential thresholded least-squares)
# Solve Theta * Xi = X_prime
lambda_val = 1e-4  # adjusted threshold for clean recovery
Xi = np.linalg.pinv(Theta).dot(X_prime)  # initial least squares

max_iter = 20
for _ in range(max_iter):
    small_inds = np.abs(Xi) < lambda_val
    Xi[small_inds] = 0.0
    for j in range(X_prime.shape[1]):
        big_inds = ~small_inds[:, j]
        if np.any(big_inds):
            Theta_sub = Theta[:, big_inds]
            Xi_sub, _, _, _ = np.linalg.lstsq(Theta_sub, X_prime[:, j], rcond=None)
            Xi[:, j] = 0.0
            Xi[big_inds, j] = Xi_sub

# Step 5: Extract and output the coefficient corresponding to the \mu x^2 term
# Library order:
# 0: 1
# 1: x
# 2: mu
# 3: x^2
# 4: x*mu
# 5: mu^2
# 6: x^3
# 7: x^2*mu  <-- This is the mu*x^2 term (mu * x^2)
# 8: x*mu^2
# 9: mu^3

mu_x2_index = 7
candidate_result = float(Xi[mu_x2_index, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))