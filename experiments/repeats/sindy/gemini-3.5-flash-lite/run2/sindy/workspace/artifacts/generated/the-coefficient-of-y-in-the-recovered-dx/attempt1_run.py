import json
import numpy as np
import pandas as pd
from itertools import combinations_with_replacement

# Step 1: Load data.csv to obtain time-series matrices X and dX
df = pd.read_csv('data.csv')
t = df['t'].values
X = df[['x', 'y', 'z']].values
dX = df[['dx', 'dy', 'dz']].values

# Step 2: Construct library matrix Theta(X) up to fifth-order polynomials
def build_library(X, max_degree=5):
    n_samples, n_features = X.shape
    library_columns = []
    
    # Constant term
    library_columns.append(np.ones((n_samples, 1)))
    
    # Polynomial terms from degree 1 to max_degree
    for degree in range(1, max_degree + 1):
        for combo in combinations_with_replacement(range(n_features), degree):
            # Compute polynomial term by multiplying the respective feature columns
            term = np.prod(X[:, combo], axis=1, keepdims=True)
            library_columns.append(term)
            
    Theta = np.hstack(library_columns)
    return Theta

Theta = build_library(X, max_degree=5)

# Step 3: Solve sparse regression via Sequential Thresholded Least-Squares (STLSQ)
def sparsify_coefficients(Theta, dX, lambda_threshold=0.1, max_iter=10, tol=1e-5):
    n_features_lib = Theta.shape[1]
    n_targets = dX.shape[1]
    
    # Initial least squares solution
    Xi = np.linalg.pinv(Theta).dot(dX)
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0
        
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            # Least squares on non-zero indices
            Xi[big_inds, ind] = np.linalg.pinv(Theta[:, big_inds]).dot(dX[:, ind])
            Xi[~big_inds, ind] = 0
            
    return Xi

Xi = sparsify_coefficients(Theta, dX, lambda_threshold=0.1)

# Step 4: Extract coefficient of the linear term 'y' in the first column vector (dx/dt)
# Let's inspect the library columns to find the index corresponding to 'y'.
# Column 0: constant (1)
# Column 1: x
# Column 2: y
# Column 3: z
# ...
# Therefore, index 2 corresponds to 'y' (since degree 1 features are x, y, z at indices 1, 2, 3).
y_coeff_index = 2

candidate_result = float(Xi[y_coeff_index, 0])

# Output the result as required
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))