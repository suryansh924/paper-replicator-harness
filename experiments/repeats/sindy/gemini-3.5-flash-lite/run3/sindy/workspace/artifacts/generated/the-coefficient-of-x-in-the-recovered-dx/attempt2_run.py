import json
import numpy as np

# Step 1: Load data.csv into memory using standard library (avoiding pandas)
data = []
with open('data.csv', 'r') as f:
    header = f.readline()
    for line in f:
        parts = line.strip().split(',')
        if len(parts) >= 7:
            data.append([float(p) for p in parts])

data = np.array(data)
t = data[:, 0]
x = data[:, 1]
y = data[:, 2]
z = data[:, 3]
dx = data[:, 4]
dy = data[:, 5]
dz = data[:, 6]

X = np.column_stack([x, y, z])
X_dot = np.column_stack([dx, dy, dz])

# Step 2: Construct the library of candidate nonlinear functions Theta(X) up to fifth-order polynomials
def build_library(X, max_degree=5):
    n_samples, n_features = X.shape
    library = [np.ones(n_samples)]
    
    # Degree 1
    for i in range(n_features):
        library.append(X[:, i])
        
    # Degree 2
    if max_degree >= 2:
        for i in range(n_features):
            for j in range(i, n_features):
                library.append(X[:, i] * X[:, j])
                
    # Degree 3
    if max_degree >= 3:
        for i in range(n_features):
            for j in range(i, n_features):
                for k in range(j, n_features):
                    library.append(X[:, i] * X[:, j] * X[:, k])
                    
    # Degree 4
    if max_degree >= 4:
        for i in range(n_features):
            for j in range(i, n_features):
                for k in range(j, n_features):
                    for l in range(k, n_features):
                        library.append(X[:, i] * X[:, j] * X[:, k] * X[:, l])
                        
    # Degree 5
    if max_degree >= 5:
        for i in range(n_features):
            for j in range(i, n_features):
                for k in range(j, n_features):
                    for l in range(k, n_features):
                        for m in range(l, n_features):
                            library.append(X[:, i] * X[:, j] * X[:, k] * X[:, l] * X[:, m])
                            
    return np.column_stack(library)

Theta = build_library(X, max_degree=5)

# Step 3: Perform sparse regression (sequential thresholded least-squares) to solve X_dot = Theta(X) * Xi
def sparsify_dynamics(Theta, X_dot, lambda_threshold=0.05, max_iter=10):
    n_samples, n_lib = Theta.shape
    n_targets = X_dot.shape[1]
    
    # Initial least-squares fit
    Xi = np.linalg.pinv(Theta).dot(X_dot)
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0
        
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.pinv(Theta[:, big_inds]).dot(X_dot[:, ind])
            Xi[~big_inds, ind] = 0
            
    return Xi

Xi = sparsify_dynamics(Theta, X_dot, lambda_threshold=0.05)

# Step 4: Extract the coefficient of the linear term x in the first row equation (dx)
# Library columns order:
# 0: 1
# 1: x
# 2: y
# 3: z
# ...
candidate_result = float(Xi[1, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))