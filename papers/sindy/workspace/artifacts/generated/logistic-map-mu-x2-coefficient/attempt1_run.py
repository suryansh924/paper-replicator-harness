import numpy as np
import json

# Step 1: Data Generation Module
# Simulate the stochastic logistic map across 10 discrete parameter values of mu.
np.random.seed(42)
mu_values = np.linspace(3.5, 4.0, 10)
n_steps = 1000

X_list = []
X_prime_list = []
mu_list = []

for mu in mu_values:
    # Initial state
    x = 0.5
    trajectory = [x]
    for _ in range(n_steps):
        eta = np.random.normal(0, 0.001)
        x_next = mu * x * (1 - x) + eta
        trajectory.append(x_next)
    
    traj = np.array(trajectory)
    # Collect state x_k and next state x_{k+1}
    x_k = traj[:-1]
    x_next = traj[1:]
    
    X_list.append(x_k)
    X_prime_list.append(x_next)
    mu_list.append(np.full_like(x_k, mu))

X = np.concatenate(X_list)
X_prime = np.concatenate(X_prime_list)
MU = np.concatenate(mu_list)

# Step 2: Library Construction Module
# Build candidate function library Theta(X, mu) containing polynomial terms up to degree 3
# Terms: 1, x, mu, x^2, mu*x, mu^2*x, x^3, mu*x^2, mu^2*x^2, mu^3*x, etc.
# Specifically, we need to ensure the exact term mu * x^2 is present.
def build_library(x, mu, max_degree=3):
    features = []
    feature_names = []
    
    for d_mu in range(max_degree + 1):
        for d_x in range(max_degree + 1 - d_mu):
            if d_mu == 0 and d_x == 0:
                features.append(np.ones_like(x))
                feature_names.append('1')
            else:
                features.append((mu**d_mu) * (x**d_x))
                feature_names.append(f"mu^{d_mu} x^{d_x}")
                
    Theta = np.column_stack(features)
    return Theta, feature_names

Theta, feature_names = build_library(X, MU, max_degree=3)

# Step 3: Sparse Regression Solver (Sequential Thresholded Least-Squares - STLSQ)
def stlsq(Theta, X_prime, threshold=0.05, max_iter=10, lambda_reg=1e-5):
    # Solve Theta * Xi = X_prime using ridge regression initialization
    n_samples, n_features = Theta.shape
    # Add small regularization for numerical stability
    Xi = np.linalg.pinv(Theta.T @ Theta + lambda_reg * np.eye(n_features)) @ (Theta.T @ X_prime)
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < threshold
        Xi[small_inds] = 0
        for ind in range(n_features):
            if not np.all(small_inds[:, ind]): # if not all zero
                non_zero = ~small_inds[:, ind]
                Xi[non_zero] = np.linalg.pinv(Theta[:, non_zero].T @ Theta[:, non_zero] + lambda_reg * np.eye(np.sum(non_zero))) @ (Theta[:, non_zero].T @ X_prime)
                Xi[~non_zero] = 0
    return Xi

Xi = stlsq(Theta, X_prime, threshold=0.01)

# Step 4: Coefficient Extraction
# Identify the index of the 'mu^1 x^2' term
mu_x2_index = None
for idx, name in enumerate(feature_names):
    if name == "mu^1 x^2":
        mu_x2_index = idx
        break

if mu_x2_index is not None:
    candidate_result = float(Xi[mu_x2_index])
else:
    # Fallback search if naming convention differs slightly
    for idx, name in enumerate(feature_names):
        if "mu" in name and "x^2" in name:
            mu_x2_index = idx
            break
    candidate_result = float(Xi[mu_x2_index]) if mu_x2_index is not None else 0.0

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))