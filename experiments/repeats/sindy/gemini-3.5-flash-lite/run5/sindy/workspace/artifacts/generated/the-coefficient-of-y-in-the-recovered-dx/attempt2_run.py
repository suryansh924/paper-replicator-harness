import json
import numpy as np
from itertools import combinations_with_replacement

# Step 1: Load data.csv into memory using standard library csv module (avoiding pandas)
import csv

t, x, y, z, dx, dy, dz = [], [], [], [], [], [], []
with open('data.csv', mode='r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        t.append(float(row['t']))
        x.append(float(row['x']))
        y.append(float(row['y']))
        z.append(float(row['z']))
        dx.append(float(row['dx']))
        dy.append(float(row['dy']))
        dz.append(float(row['dz']))

X = np.column_stack((x, y, z))
X_dot = np.column_stack((dx, dy, dz))

# Step 2: Construct the library matrix Theta(X) up to fifth-order polynomial terms
# in x, y, and z, ensuring column ordering matches standard polynomial enumeration.
def build_library(X, max_degree=5):
    n_samples, n_features = X.shape
    library_columns = [np.ones((n_samples, 1))]  # Constant term
    
    for degree in range(1, max_degree + 1):
        for combo in combinations_with_replacement(range(n_features), degree):
            col = np.prod(X[:, combo], axis=1, keepdims=True)
            library_columns.append(col)
            
    Theta = np.hstack(library_columns)
    return Theta

Theta = build_library(X, max_degree=5)

# Step 3: Execute the sparse regression optimization routine (sequential thresholded least-squares)
# for each equation row to obtain the coefficient matrix Xi.
def sparsify_dynamics(Theta, X_dot, lambda_val=0.1, max_iter=10):
    n_targets = X_dot.shape[1]
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0
            
    return Xi

Xi = sparsify_dynamics(Theta, X_dot, lambda_val=0.1)

# Step 4: Extract and output the coefficient value corresponding to the y term
# in the recovered dx equation.
# Degree 0: 1 (index 0)
# Degree 1: x (index 1), y (index 2), z (index 3)
# Therefore, the coefficient of y in the dx equation corresponds to index 2 of Xi[:, 0].

candidate_result = float(Xi[2, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))