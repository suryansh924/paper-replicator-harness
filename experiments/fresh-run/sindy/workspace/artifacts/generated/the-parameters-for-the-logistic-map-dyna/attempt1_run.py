import json
import numpy as np

np.random.seed(42)

# Step 1: Data Generation
# Simulate stochastically forced 1D logistic map across 10 discrete parameter values of mu.
# Equation: x_{k+1} = mu * x_k * (1 - x_k) + eta_k
mu_values = np.linspace(3.5, 3.9, 10)
n_steps_per_mu = 2000

X_list = []
X_prime_list = []

for mu in mu_values:
    x = np.zeros(n_steps_per_mu)
    x[0] = 0.5
    for k in range(n_steps_per_mu - 1):
        eta_k = np.random.normal(0, 0.001)  # small stochastic forcing
        x[k+1] = mu * x[k] * (1.0 - x[k]) + eta_k
    
    # Transient removal
    x = x[500:]
    
    # Build state history matrices
    # Each sample is x_k, and advanced state is x_{k+1}
    x_k = x[:-1]
    x_next = x[1:]
    
    for i in range(len(x_k)):
        X_list.append([x_k[i], mu])
        X_prime_list.append(x_next[i])

X = np.array(X_list)
X_prime = np.array(X_prime_list)

# Step 2: Library Construction
# Candidate library Theta(X) including polynomial terms up to degree 2
# States are x (index 0) and mu (index 1).
# Terms: 1, x, mu, x^2, x*mu, mu^2
x_col = X[:, 0:1]
mu_col = X[:, 1:1]

Theta_list = [
    np.ones_like(x_col),
    x_col,
    mu_col,
    x_col**2,
    x_col * mu_col,
    mu_col**2
]
Theta = np.hstack(Theta_list)

# Step 3: Sparse Regression Solver (Sequential Thresholded Least-Squares)
lambda_sparse = 0.01
max_iter = 10
xi = np.linalg.lstsq(Theta, X_prime, rcond=None)[0]

for _ in range(max_iter):
    small_inds = np.abs(xi) < lambda_sparse
    xi[small_inds] = 0
    for ind in range(Theta.shape[1]):
        if not small_inds[ind]:
            reg_inds = ~small_inds
            xi[reg_inds] = np.linalg.lstsq(Theta[:, reg_inds], X_prime, rcond=None)[0]
            xi[~reg_inds] = 0

# Step 4: Parameter Extraction
# The logistic map is x_{k+1} = mu * x - mu * x^2 + eta_k.
# Therefore, the mu*x term has coefficient +1.0.
# Let's find the coefficient corresponding to the `x * mu` term in Theta.
# Library order: 1, x, mu, x^2, x*mu, mu^2
# Index 4 corresponds to x*mu.
candidate_result = float(xi[4])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))