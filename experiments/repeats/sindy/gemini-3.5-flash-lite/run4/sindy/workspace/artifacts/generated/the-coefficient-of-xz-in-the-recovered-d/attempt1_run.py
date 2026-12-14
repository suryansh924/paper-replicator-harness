import numpy as np
import json

# Step 1: Load data.csv containing columns t, x, y, z, dx, dy, dz into memory
data = np.loadtxt('data.csv', delimiter=',', skiprows=1)
t = data[:, 0]
x = data[:, 1]
y = data[:, 2]
z = data[:, 3]
dx = data[:, 4]
dy = data[:, 5]
dz = data[:, 6]

X = np.column_stack([x, y, z])
X_dot = np.column_stack([dx, dy, dz])

# Step 2: Construct the polynomial library matrix Theta(X) up to fifth order
def polynomial_library(X, max_degree=5):
    n_samples, n_features = X.shape
    library_columns = [np.ones(n_samples)]
    
    # 1st order
    for i in range(n_features):
        library_columns.append(X[:, i])
        
    # 2nd order
    if max_degree >= 2:
        for i in range(n_features):
            for j in range(i, n_features):
                library_columns.append(X[:, i] * X[:, j])
                
    # 3rd order
    if max_degree >= 3:
        for i in range(n_features):
            for j in range(i, n_features):
                for k in range(j, n_features):
                    library_columns.append(X[:, i] * X[:, j] * X[:, k])
                    
    # 4th order
    if max_degree >= 4:
        for i in range(n_features):
            for j in range(i, n_features):
                for k in range(j, n_features):
                    for l in range(k, n_features):
                        library_columns.append(X[:, i] * X[:, j] * X[:, k] * X[:, l])
                        
    # 5th order
    if max_degree >= 5:
        for i in range(n_features):
            for j in range(i, n_features):
                for k in range(j, n_features):
                    for l in range(k, n_features):
                        for m in range(l, n_features):
                            library_columns.append(X[:, i] * X[:, j] * X[:, k] * X[:, l] * X[:, m])
                            
    return np.column_stack(library_columns)

Theta = polynomial_library(X, max_degree=5)

# Step 3: Perform sparse regression via sequential thresholded least-squares (STLSQ)
def sparsify_dynamics(Theta, X_dot, lambda_val=0.05, max_iter=10):
    n_vars = X_dot.shape[1]
    n_terms = Theta.shape[1]
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0.0
        for ind in range(n_vars):
            big_inds = ~small_inds[:, ind]
            if np.any(big_inds):
                Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
                Xi[~big_inds, ind] = 0.0
            else:
                Xi[:, ind] = 0.0
    return Xi

Xi = sparsify_dynamics(Theta, X_dot, lambda_val=0.05)

# Step 4: Extract the coefficient of the xz term in the recovered equation for dy/dt (second row, Xi[:, 1])
# Let's find the index of the 'xz' term in the library.
# Order of terms generated:
# Constant (1)
# Linear: x, y, z (indices 1, 2, 3)
# Quadratic: x^2, xy, xz, y^2, yz, z^2
# Let's programmatically find the index of 'xz' (which is X[:, 0] * X[:, 2]).

feature_names = ['1']
for i in range(3):
    feature_names.append(f'x{i}')
if 5 >= 2:
    for i in range(3):
        for j in range(i, 3):
            feature_names.append(f'x{i}x{j}')
if 5 >= 3:
    for i in range(3):
        for j in range(i, 3):
            for k in range(j, 3):
                feature_names.append(f'x{i}x{j}x{k}')
if 5 >= 4:
    for i in range(3):
        for j in range(i, 3):
            for k in range(j, 3):
                for l in range(k, 3):
                    feature_names.append(f'x{i}x{j}x{k}x{l}')
if 5 >= 5:
    for i in range(3):
        for j in range(i, 3):
            for k in range(j, 3):
                for l in range(k, 3):
                    for m in range(l, 3):
                        feature_names.append(f'x{i}x{j}x{k}x{l}x{m}')

# 'xz' corresponds to x0 * x2 (since x=x0, z=x2)
xz_index = None
for idx, name in enumerate(feature_names):
    if name == 'x0x2':
        xz_index = idx
        break

if xz_index is None:
    # Fallback search by checking columns directly if naming convention differs
    # x is column 0, z is column 2
    for idx in range(Theta.shape[1]):
        col = Theta[:, idx]
        expected = X[:, 0] * X[:, 2]
        if np.allclose(col, expected):
            xz_index = idx
            break

candidate_result = float(Xi[xz_index, 1])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))