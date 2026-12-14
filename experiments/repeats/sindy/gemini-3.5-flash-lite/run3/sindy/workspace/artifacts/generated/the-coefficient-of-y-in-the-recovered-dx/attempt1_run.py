import json
import numpy as np

# Step 1: Load data.csv into memory to obtain state data X and derivative data X_dot.
data = np.loadtxt('data.csv', delimiter=',', skiprows=1)
# Columns: t, x, y, z, dx, dy, dz
# State variables: x, y, z (columns 1, 2, 3)
X_states = data[:, 1:4]
# Derivatives: dx, dy, dz (columns 4, 5, 6)
X_dot = data[:, 4:7]

# Step 2: Implement the polynomial feature library generator Theta(X) up to fifth order for input states (x, y, z).
def polynomial_library(X, max_degree=5):
    n_samples, n_features = X.shape
    # Generate combinations of powers up to max_degree
    from itertools import combinations_with_replacement
    
    powers = []
    for degree in range(max_degree + 1):
        for combo in combinations_with_replacement(range(n_features), degree):
            p = [0] * n_features
            for c in combo:
                p[c] += 1
            powers.append(p)
            
    powers = np.array(powers)
    
    # Compute Theta
    Theta = np.ones((n_samples, len(powers)))
    for i, p in enumerate(powers):
        for j in range(n_features):
            if p[j] > 0:
                Theta[:, i] *= X[:, j] ** p[j]
                
    return Theta, powers

Theta, powers = polynomial_library(X_states, max_degree=5)

# Step 3: Perform sparse regression on each column of X_dot using Theta(X) as the feature matrix to obtain the coefficient matrix Xi.
# Using Sequential Thresholded Least Squares (STLSQ)
def sparsify_coefficients(Theta, X_dot, lambda_threshold=0.1, max_iter=10, tol=1e-5):
    n_features = Theta.shape[1]
    n_targets = X_dot.shape[1]
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0
            
    return Xi

# We can tune lambda to find the sparse representation cleanly, or use a standard small threshold
Xi = sparsify_coefficients(Theta, X_dot, lambda_threshold=0.05)

# Step 4: Extract and output the scalar value representing the coefficient of the y term in the first row equation (dx)
# Find the index of the linear y feature: p = [0, 1, 0] for (x, y, z)
y_linear_power = np.array([0, 1, 0])
y_index = -1
for i, p in enumerate(powers):
    if np.array_equal(p, y_linear_power):
        y_index = i
        break

candidate_result = float(Xi[y_index, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))