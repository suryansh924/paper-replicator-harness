import json
import numpy as np

# Step 1: Load data.csv to acquire the time-series matrices X and X_dot
# (Using standard library csv to avoid pandas dependency)
import csv

t_list = []
x_list = []
y_list = []
z_list = []
dx_list = []
dy_list = []
dz_list = []

with open('data.csv', mode='r') as f:
    reader = csv.DictReader(f)
    for row in reader:
        t_list.append(float(row['t']))
        x_list.append(float(row['x']))
        y_list.append(float(row['y']))
        z_list.append(float(row['z']))
        dx_list.append(float(row['dx']))
        dy_list.append(float(row['dy']))
        dz_list.append(float(row['dz']))

X = np.column_stack([x_list, y_list, z_list])
X_dot = np.column_stack([dx_list, dy_list, dz_list])

# Step 2: Build the candidate library matrix Theta(X) up to degree 5
def build_library(X, max_degree=5):
    n_samples, n_features = X.shape
    lib = [np.ones((n_samples, 1))]
    
    # Degree 1
    lib.append(X)
    
    # Higher degrees up to max_degree
    from itertools import combinations_with_replacement
    for d in range(2, max_degree + 1):
        for comb in combinations_with_replacement(range(n_features), d):
            col = np.prod(X[:, comb], axis=1, keepdims=True)
            lib.append(col)
            
    return np.hstack(lib)

Theta = build_library(X, max_degree=5)

# Step 3: Perform sparse regression (sequential thresholded least squares)
def sparsify_coefficients(Theta, X_dot, lambda_val=0.05, max_iter=10):
    n_samples, n_basis = Theta.shape
    _, n_states = X_dot.shape
    
    # Initial least squares fit
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0
        
        for state in range(n_states):
            big_inds = ~small_inds[:, state]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, state] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, state], rcond=None)[0]
            Xi[~big_inds, state] = 0
            
    return Xi

Xi = sparsify_coefficients(Theta, X_dot, lambda_val=0.05)

# Step 4: Extract the specific scalar coefficient corresponding to the z term in the third equation governing dz/dt
# Library structure:
# Column 0: 1 (constant)
# Column 1: x
# Column 2: y
# Column 3: z
# Therefore, the linear term 'z' is at index 3 of the library.
z_term_index = 3
xi_3 = Xi[:, 2] # third equation coefficients
candidate_result = float(xi_3[z_term_index])

# Write out the result
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))