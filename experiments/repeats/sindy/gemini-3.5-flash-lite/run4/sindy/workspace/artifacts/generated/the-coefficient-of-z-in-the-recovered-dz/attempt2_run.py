import json
import numpy as np

# Step 1: Load data.csv into memory using numpy genfromtxt (since pandas is not installed)
data = np.genfromtxt('data.csv', delimiter=',', skip_header=1)
# Columns in data.csv: t, x, y, z, dx, dy, dz
# Indices: 0:t, 1:x, 2:y, 3:z, 4:dx, 5:dy, 6:dz
X = data[:, 1:4]
X_dot = data[:, 4:7]

# Step 2: Construct the library matrix Theta(X) up to fifth-order polynomials
def build_library(X, max_degree=5):
    n_samples, n_features = X.shape
    from itertools import combinations_with_replacement
    
    lib = [np.ones((n_samples, 1))] # Constant term
    
    for degree in range(1, max_degree + 1):
        for comb in combinations_with_replacement(range(n_features), degree):
            term = np.prod(X[:, comb], axis=1, keepdims=True)
            lib.append(term)
            
    Theta = np.hstack(lib)
    return Theta

Theta = build_library(X, max_degree=5)

# Step 3: Solve the sparse regression problem via sequential thresholded least-squares (STLSQ)
def sparsify_dynamics(Theta, X_dot, lambda_sparse=0.05, max_iter=10):
    n_targets = X_dot.shape[1]
    
    # Initial guess: Least squares
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_sparse
        Xi[small_inds] = 0
        
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0
            
    return Xi

Xi = sparsify_dynamics(Theta, X_dot, lambda_sparse=0.05)

# Step 4: Extract the coefficient corresponding to the z term in the third row equation (dz/dt)
# Theta columns order:
# 0: constant (1)
# 1: x
# 2: y
# 3: z
z_col_idx = 3

# xi_3 is the third column of Xi (corresponding to dz/dt)
xi_3 = Xi[:, 2]

# The coefficient of the linear z term
candidate_result = float(xi_3[z_col_idx])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))