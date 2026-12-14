import numpy as np
import json
from itertools import combinations_with_replacement

# Build Step 1: Data Loading Module
# Load data.csv to construct state matrix X and derivative matrix X_dot without using pandas
data = np.loadtxt('data.csv', delimiter=',', skiprows=1)
# Columns: t, x, y, z, dx, dy, dz
X = data[:, 1:4]
X_dot = data[:, 4:7]

# Build Step 2: Feature Library Builder Function
# Construct polynomial library Theta(X) up to degree 5
def build_feature_library(X, degree=5):
    m, n = X.shape
    lib_cols = [np.ones(m)]
    col_names = ['1']
    var_names = ['x', 'y', 'z']
    
    # Generate all combinations of variables for degrees 1 to degree
    for d in range(1, degree + 1):
        for c in combinations_with_replacement(range(n), d):
            col = np.prod(X[:, c], axis=1)
            lib_cols.append(col)
            name = ''.join(sorted([var_names[i] for i in c]))
            col_names.append(name)
            
    Theta = np.column_stack(lib_cols)
    return Theta, col_names

Theta, col_names = build_feature_library(X, degree=5)

# Build Step 3: Sparse Regression Solver (Sequential Thresholded Least-Squares)
def sparsify_coefficients(Theta, X_dot, lambda_val=0.1, max_iter=10):
    n_targets = X_dot.shape[1]
    
    # Initial least-squares fit
    Xi = np.linalg.pinv(Theta).dot(X_dot)
    
    for it in range(max_iter):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0
        
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            # Least squares on active columns
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0
            
    return Xi

lambda_val = 0.1
Xi = sparsify_coefficients(Theta, X_dot, lambda_val=lambda_val)

# Build Step 4: Model Extraction
# Extract the coefficient of the 'xz' term in the recovered y equation (second row, Xi[:, 1])
xz_index = col_names.index('xz')
candidate_result = float(Xi[xz_index, 1])

# Output result
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))