import json
import numpy as np

# Step 1: Simulate the 1D logistic map with stochastic forcing across 10 discrete parameter values of mu
np.random.seed(42)
mu_values = np.linspace(3.5, 4.0, 10)
n_steps = 1000
X_list = []
X_next_list = []
Mu_list = []

for mu in mu_values:
    x = 0.5 * np.ones(n_steps)
    eta = 0.001 * np.random.randn(n_steps)
    for k in range(n_steps - 1):
        x[k+1] = mu * x[k] * (1.0 - x[k]) + eta[k]
    # Collect state transitions: x_k to x_{k+1} along with mu
    for k in range(n_steps - 1):
        X_list.append([x[k], mu])
        X_next_list.append(x[k+1])

X_data = np.array(X_list)          # columns: [x, mu]
X_prime = np.array(X_next_list)    # target: x_{k+1}

x_col = X_data[:, 0]
mu_col = X_data[:, 1]

# Step 2: Build the candidate library construction function Theta(X)
# We want polynomial terms in x and mu up to appropriate degree to capture mu*x and mu*x^2
# Library terms: 1, x, mu, x^2, x*mu, mu^2, x^2*mu, etc.
# Specifically, we need to capture mu*x and -mu*x^2.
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

# Step 3: Implement sparse regression solver (sequential thresholded least-squares)
def sparsify_dynamics(Theta, X_prime, lambda_val):
    xi = np.linalg.lstsq(Theta, X_prime, rcond=None)[0]
    n_features = Theta.shape[1]
    for _ in range(10):
        small_inds = np.abs(xi) < lambda_val
        xi[small_inds] = 0.0
        for ind in range(n_features):
            big_inds = ~small_inds[:, ind] if xi.ndim > 1 else ~small_inds
            if np.sum(big_inds) == 0:
                continue
            xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_prime, rcond=None)[0]
    return xi

# Find a suitable sparsity threshold
lambda_val = 0.01
Xi = sparsify_dynamics(Theta, X_prime, lambda_val)

# Step 4: Extract the recovered coefficient of the mu*x^2 term
# The columns of Theta correspond to:
# 0: 1
# 1: x
# 2: mu
# 3: x^2
# 4: x*mu
# 5: x^2*mu (which represents mu * x^2)
# Let's identify the index corresponding to x^2 * mu (or mu * x^2)
# In our list: x_col**2 * mu_col is at index 5.
candidate_result = float(Xi[5])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))