import json
import numpy as np
import pandas as pd

# Step 1: Load data.csv into memory, extracting state matrix X and derivative matrix X_dot
df = pd.read_csv('data.csv')
X = df[['x', 'y', 'z']].values
X_dot = df[['dx', 'dy', 'dz']].values

# Step 2: Construct the library matrix Theta(X) up to fifth-order polynomials
def build_library(X, max_degree=5):
    n_samples, n_features = X.shape
    # We will generate polynomial features up to max_degree
    from itertools import combinations_with_replacement
    
    # Generate all combinations of indices for terms up to max_degree
    lib = [np.ones((n_samples, 1))] # Constant term
    
    for degree in range(1, max_degree + 1):
        for comb in combinations_with_replacement(range(n_features), degree):
            # Multiply columns according to combination
            term = np.prod(X[:, comb], axis=1, keepdims=True)
            lib.append(term)
            
    Theta = np.hstack(lib)
    return Theta

Theta = build_library(X, max_degree=5)

# Step 3: Solve the sparse regression problem via sequential thresholded least-squares (STLSQ)
def sparsify_dynamics(Theta, X_dot, lambda_sparse=0.1, max_iter=10, tol=1e-5):
    n_samples, n_features = Theta.shape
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

# Tune lambda appropriately for noise and sample size if needed, using standard default here
Xi = sparsify_dynamics(Theta, X_dot, lambda_sparse=0.05)

# Step 4: Extract the coefficient corresponding to the z term in the third row equation (dz/dt)
# Let's identify which column in Theta corresponds to the linear term 'z'.
# Theta columns order:
# 0: constant (1)
# 1: x
# 2: y
# 3: z
# Let's verify by finding the exact column index for 'z'.
# The features are generated in order: constant, degree 1 (x, y, z), degree 2, etc.
# So index 3 should be 'z'.
z_col_idx = 3

# Xi is shape (n_library_terms, n_state_variables)
# xi_3 is the third column of Xi (corresponding to dz/dt)
xi_3 = Xi[:, 2]

# The coefficient of the linear z term
candidate_result = float(xi_3[z_col_idx])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))