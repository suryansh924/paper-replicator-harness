import json
import numpy as np

# Step 1: Data Generation Module
# Simulate the stochastic logistic map across 10 discrete parameter values of mu.
np.random.seed(42)
mu_values = np.linspace(3.5, 4.0, 10)
n_steps = 2000

X_list = []
X_prime_list = []
mu_list = []

for mu in mu_values:
    # Initial state avoiding transient / fixed points
    x = 0.2
    trajectory = [x]
    for _ in range(n_steps):
        eta = np.random.normal(0, 1e-4)
        x_next = mu * x * (1 - x) + eta
        trajectory.append(x_next)
    
    traj = np.array(trajectory)
    # Collect state x_k and next state x_{k+1} (discarding early transients)
    x_k = traj[100:-1]
    x_next = traj[101:]
    
    X_list.append(x_k)
    X_prime_list.append(x_next)
    mu_list.append(np.full_like(x_k, mu))

X = np.concatenate(X_list)
X_prime = np.concatenate(X_prime_list)
MU = np.concatenate(mu_list)

# Step 2: Library Construction Module
# Build candidate function library Theta(X, mu) containing polynomial terms up to degree 3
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
def stlsq(Theta, X_prime, threshold=0.01, max_iter=10):
    n_samples, n_features = Theta.shape
    # Initial least squares solution without arbitrary ridge regularization biasing coefficients
    Xi = np.linalg.lstsq(Theta, X_prime, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < threshold
        Xi[small_inds] = 0
        non_zero = ~small_inds
        if np.any(non_zero):
            Xi[non_zero], _, _, _ = np.linalg.lstsq(Theta[:, non_zero], X_prime, rcond=None)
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
    for idx, name in enumerate(feature_names):
        if "mu" in name and "x^2" in name:
            mu_x2_index = idx
            break
    candidate_result = float(Xi[mu_x2_index]) if mu_x2_index is not None else 0.0

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))