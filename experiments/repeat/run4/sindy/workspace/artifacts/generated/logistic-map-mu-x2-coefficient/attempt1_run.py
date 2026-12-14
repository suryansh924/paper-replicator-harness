import json
import numpy as np

# Step 1: Data Generation Module
# Simulate the 1D logistic map with stochastic forcing across 10 discrete parameter values of mu.
np.random.seed(42)
mu_values = np.linspace(3.5, 3.9, 10)
n_steps = 1000
dt_noise = 0.001

X_list = []
X_next_list = []

for mu in mu_values:
    # We maintain an augmented state vector [x_k, mu_k]^T
    x = 0.5 * np.ones(n_steps)
    mu_traj = mu * np.ones(n_steps)
    
    for k in range(n_steps - 1):
        eta_k = np.random.normal(0, dt_noise)
        x[k+1] = mu * x[k] * (1.0 - x[k]) + eta_k
    
    # Construct combined state trajectory
    # State at time k: [x_k, mu_k]
    # State at time k+1: [x_{k+1}, mu_{k+1}]
    for k in range(n_steps - 1):
        X_list.append([x[k], mu_traj[k]])
        X_next_list.append([x[k+1], mu_traj[k+1]])

X = np.array(X_list)
X_next = np.array(X_next_list)

# Step 2: Library Construction Module
# Build candidate nonlinear library Theta(X) containing polynomial terms up to degree 3.
# Columns: [1, x, mu, x^2, x*mu, mu^2, x^3, x^2*mu, x*mu^2, mu^3, ...]
def build_library(data, degree=3):
    n_samples, n_features = data.shape
    features = [np.ones((n_samples, 1))]
    
    # Degree 1
    for i in range(n_features):
        features.append(data[:, i:i+1])
        
    # Degree 2
    if degree >= 2:
        for i in range(n_features):
            for j in range(i, n_features):
                features.append(data[:, i:i+1] * data[:, j:j+1])
                
    # Degree 3
    if degree >= 3:
        for i in range(n_features):
            for j in range(i, n_features):
                for k in range(j, n_features):
                    features.append(data[:, i:i+1] * data[:, j:j+1] * data[:, k:k+1])
                    
    return np.hstack(features)

Theta = build_library(X, degree=3)

# Step 3: Sparse Regression Solver
# Implement Sequential Thresholded Least-Squares (STLSQ)
def stlsq(Theta, X_next, lambda_val=0.01, max_iter=10, tol=1e-5):
    n_samples, n_features = Theta.shape
    n_targets = X_next.shape[1]
    
    # Initial guess using least-squares
    Xi = np.linalg.lstsq(Theta, X_next, rcond=None)[0]
    
    for iter_num in range(max_iter):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0.0
        
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_next[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0.0
            
    return Xi

lambda_sparse = 0.005
Xi = stlsq(Theta, X_next, lambda_val=lambda_sparse)

# Step 4: Execution and Extraction
# Map library terms to find the coefficient of the mu * x^2 term in the equation for x_{k+1}.
# Let's inspect library headers to identify the exact index for mu * x^2.
# Features order for data = [x, mu]:
# 0: 1
# 1: x
# 2: mu
# 3: x^2
# 4: x*mu
# 5: mu^2
# 6: x^3
# 7: x^2*mu  <-- this is x^2 * mu (which is mu * x^2)
# 8: x*mu^2
# 9: mu^3

# Let's verify by explicitly reconstructing the library feature names or indices.
# Features:
# [1, x, mu, x^2, x*mu, mu^2, x^3, x^2*mu, x*mu^2, mu^3]
# Target 0 is x_{k+1}.
candidate_result = float(Xi[7, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))