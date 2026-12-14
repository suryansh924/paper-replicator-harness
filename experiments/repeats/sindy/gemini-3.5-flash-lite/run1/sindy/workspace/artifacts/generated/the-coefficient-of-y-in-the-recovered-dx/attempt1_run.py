import json
import numpy as np
from itertools import combinations_with_replacement

# Step 1: Load data.csv into memory
data = np.loadtxt('data.csv', delimiter=',', skiprows=1)
# columns: t, x, y, z, dx, dy, dz
# X corresponds to states (x, y, z), columns 1, 2, 3
# X_dot corresponds to derivatives (dx, dy, dz), columns 4, 5, 6
X = data[:, 1:4]
X_dot = data[:, 4:7]

# Step 2: Feature library generator function for polynomials up to degree 5
def build_library(X, max_degree=5):
    n_samples, n_features = X.shape
    library_columns = [np.ones((n_samples, 1))]
    
    for degree in range(1, max_degree + 1):
        for combs in combinations_with_replacement(range(n_features), degree):
            col = np.prod(X[:, combs], axis=1, keepdims=True)
            library_columns.append(col)
            
    Theta = np.hstack(library_columns)
    return Theta

Theta = build_library(X, max_degree=5)

# Step 3: Sparse regression solver (Sequential Thresholded Least Squares - STLSQ)
def sparsify_dynamics(Theta, X_dot, lambda_val=0.02, max_iter=10, tol=1e-5):
    n_vars = X_dot.shape[1]
    n_lib = Theta.shape[1]
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0
        for ind in range(n_vars):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0
            
    return Xi

Xi = sparsify_dynamics(Theta, X_dot)

# Step 4: Extract and output the coefficient corresponding to the y term in the recovered dx equation (xi_1)
# Library mapping for degree 1:
# Index 0: 1 (constant)
# Index 1: x
# Index 2: y
# Index 3: z
# Let's verify exact indices by re-generating the combination list for degree 1
degree_1_combs = list(combinations_with_replacement(range(3), 1))
# index 0 is constant, so index of y (which is feature 1) should be:
# constant is col 0. 
# degree 1 terms: x (col 1), y (col 2), z (col 3)
y_index = 2

candidate_result = float(Xi[y_index, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))