import json
import numpy as np
import pandas as x_data_loader
from itertools import combinations_with_replacement

# Build order step 1: Load data.csv containing columns t,x,y,z,dx,dy,dz
df = x_data_loader.read_csv("data.csv")
t = df['t'].values
x = df['x'].values
y = df['y'].values
z = df['z'].values
dx = df['dx'].values
dy = df['dy'].values
dz = df['dz'].values

X = np.column_stack([x, y, z])
X_dot = np.column_stack([dx, dy, dz])

# Build order step 2: Build the library matrix Theta(X) up to fifth-order polynomials
def build_library(X, max_degree=5):
    m, n = X.shape
    library = [np.ones(m)]
    
    for degree in range(1, max_degree + 1):
        for indices in combinations_with_replacement(range(n), degree):
            term = np.prod(X[:, indices], axis=1)
            library.append(term)
            
    return np.column_stack(library)

Theta = build_library(X, max_degree=5)

# Build order step 3: Perform sparse regression (sequential thresholded least-squares)
def sparsify_coefficients(Theta, X_dot, lambda_val=0.05, max_iter=10):
    n_samples, n_features = Theta.shape
    n_targets = X_dot.shape[1]
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0
        
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if not np.any(big_inds):
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0
            
    return Xi

Xi = sparsify_coefficients(Theta, X_dot, lambda_val=0.05)

# Build order step 4: Extract the scalar coefficient corresponding to the xz term in the second row equation (dy/dt)
# Let's find the index of the 'xz' term in the library up to degree 5.
# The library structure:
# Degree 0: 1 (index 0)
# Degree 1: x, y, z (indices 1, 2, 3)
# Degree 2: x^2, xy, xz, y^2, yz, z^2
# Let's dynamically find the exact index for 'xz' (i.e. x^1 * z^1).
n = X.shape[1]
xz_index = None
idx = 0
for degree in range(1, 6):
    for indices in combinations_with_replacement(range(n), degree):
        idx += 1
        # Check if indices correspond to x (0) and z (2)
        if degree == 2 and sorted(indices) == [0, 2]:
            xz_index = idx
            break
    if xz_index is not None:
        break

# dy/dt is the second column of X_dot, corresponding to the second column of Xi (index 1)
candidate_result = float(Xi[xz_index, 1])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))