import numpy as np
import pandas as pd
import json

# Step 1: Load data.csv, extracting columns t, x, y, z, dx, dy, dz into state matrix X and derivative matrix dX.
df = pd.read_csv('data.csv')
t = df['t'].values
X = df[['x', 'y', 'z']].values
dX = df[['dx', 'dy', 'dz']].values

# Step 2: Construct the library matrix Theta(X) using polynomial features up to fifth order of the columns of X.
def polynomial_library(X, max_degree=5):
    n_samples, n_features = X.shape
    features = [np.ones((n_samples, 1))]
    
    # Degree 1
    features.append(X)
    
    # Higher degrees
    from itertools import combinations_with_replacement
    for d in range(2, max_degree + 1):
        for combo in combinations_with_replacement(range(n_features), d):
            col = np.prod(X[:, combo], axis=1, keepdims=True)
            features.append(col)
            
    Theta = np.hstack(features)
    return Theta

Theta = polynomial_library(X, max_degree=5)

# Identify the index for the linear term 'x' in Theta.
# Order of features:
# 0: constant (1)
# 1: x
# 2: y
# 3: z
# ... let's verify by finding the feature indices explicitly.
# The columns correspond to combinations.
# Let's write a helper to match feature names to columns to be 100% robust.
def get_feature_names(n_features, max_degree=5):
    names = ['1']
    # We know the feature order: constant, then linear (x, y, z), then quadratic, etc.
    # Let's inspect how itertools generates them:
    from itertools import combinations_with_replacement
    feature_tuples = [()]
    for d in range(1, max_degree + 1):
        for combo in combinations_with_replacement(range(n_features), d):
            feature_tuples.append(combo)
    return feature_tuples

feature_tuples = get_feature_names(3, max_degree=5)
x_index = feature_tuples.index((0,)) # (0,) corresponds to x since x is column 0 in X

# Step 3: Perform sparse regression (sequential thresholded least-squares) to identify the sparse coefficient matrix Xi
def sparsify_least_squares(Theta, dX, lambda_val=0.05, max_iter=10, tol=1e-5):
    n_samples, n_features = Theta.shape
    n_targets = dX.shape[1]
    Xi = np.zeros((n_features, n_targets))
    
    for k in range(n_targets):
        d_k = dX[:, k]
        xi_k = np.linalg.lstsq(Theta, d_k, rcond=None)[0]
        
        for _ in range(max_iter):
            small_inds = np.abs(xi_k) < lambda_val
            xi_k[small_inds] = 0.0
            
            big_inds = ~small_inds
            if np.sum(big_inds) == 0:
                break
                
            xi_k_new = np.zeros_like(xi_k)
            xi_k_new[big_inds] = np.linalg.lstsq(Theta[:, big_inds], d_k, rcond=None)[0]
            
            if np.max(np.abs(xi_k_new - xi_k)) < tol:
                xi_k = xi_k_new
                break
            xi_k = xi_k_new
            
        Xi[:, k] = xi_k
        
    return Xi

lambda_val = 0.05
Xi = sparsify_least_squares(Theta, dX, lambda_val=lambda_val)

# Step 4: Extract candidate_result, defined precisely as the scalar coefficient corresponding to the linear x term in the first row equation
candidate_result = float(Xi[x_index, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))