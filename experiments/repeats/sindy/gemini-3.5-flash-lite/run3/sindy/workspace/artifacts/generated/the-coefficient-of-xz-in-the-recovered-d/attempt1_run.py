import numpy as np
import pandas as pd
import json

# Build Step 1: Data Loading Module
# Load data.csv to construct state matrix X and derivative matrix X_dot
df = pd.read_csv('data.csv')
X = df[['x', 'y', 'z']].values
X_dot = df[['dx', 'dy', 'dz']].values

# Build Step 2: Feature Library Builder Function
# Construct polynomial library Theta(X) up to degree 5
def build_feature_library(X, degree=5):
    m, n = X.shape
    # Count total terms in polynomial expansion up to given degree
    # For n=3 variables and degree=5: C(3+5, 5) = C(8,5) = 56 terms
    features = [np.ones((m, 1))]
    
    # Degree 1
    features.append(X)
    
    # Helper to generate higher degrees recursively or via combinations
    def get_combinations(n_vars, deg):
        if deg == 1:
            return np.eye(n_vars, dtype=int)
        prev = get_combinations(n_vars, deg - 1)
        res = []
        for p in prev:
            start = np.where(p == np.max(p))[0][0] # to avoid permutations, keep non-decreasing indices
            # actually standard multiset combinations:
            pass
        
    # Standard implementation using itertools for polynomial library up to degree 5
    from itertools import combinations_with_replacement
    
    lib_cols = [np.ones(m)]
    col_names = ['1']
    
    # Generate all combinations of variables for degrees 1 to 5
    for d in range(1, degree + 1):
        for c in combinations_with_replacement(range(n), d):
            col = np.prod(X[:, c], axis=1)
            lib_cols.append(col)
            # track names to find xz in y equation easily
            var_names = ['x', 'y', 'z']
            name = ''.join(sorted([var_names[i] for i in c]))
            col_names.append(name)
            
    Theta = np.column_stack(lib_cols)
    return Theta, col_names

Theta, col_names = build_feature_library(X, degree=5)

# Build Step 3: Sparse Regression Solver (Sequential Thresholded Least-Squares)
def sparsify_coefficients(Theta, X_dot, lambda_val=0.05, max_iter=10, tol=1e-5):
    n_samples, n_features = Theta.shape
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

# Choose an appropriate threshold lambda for SINDy
# Since data is noisy, a moderate threshold helps isolate the true sparse dynamics
lambda_val = 0.1
Xi = sparsify_coefficients(Theta, X_dot, lambda_val=lambda_val)

# Build Step 4: Model Extraction
# Extract the coefficient of the 'xz' term in the recovered y equation (second row, Xi[:, 1])
xz_index = col_names.index('xz')
candidate_result = float(Xi[xz_index, 1])

# Output result
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))