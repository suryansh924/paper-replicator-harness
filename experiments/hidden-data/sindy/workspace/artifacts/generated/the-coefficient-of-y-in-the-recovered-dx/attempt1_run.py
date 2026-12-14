import json
import numpy as np

# Step 1: Load data.csv into memory, extracting time t, state matrices X, and derivative matrices dX.
data = np.loadtxt('data.csv', delimiter=',', skiprows=1)
t = data[:, 0]
X = data[:, 1:4]      # columns for x, y, z
dX = data[:, 4:7]     # columns for dx, dy, dz

# Step 2: Implement the library generation function Theta(X) to compute all polynomial combinations up to 5th order.
def polynomial_library(X, max_degree=5):
    n_samples, n_features = X.shape
    # Generate combinations of indices for polynomials up to max_degree
    import itertools
    
    powers = []
    for d in range(max_degree + 1):
        for combo in itertools.combinations_with_replacement(range(n_features), d):
            if d == 0:
                powers.append([0]*n_features)
            else:
                p = [0]*n_features
                for idx in combo:
                    p[idx] += 1
                powers.append(p)
    
    powers = np.array(powers)
    n_lib = len(powers)
    
    Theta = np.ones((n_samples, n_lib))
    for i in range(n_lib):
        p = powers[i]
        for j in range(n_features):
            if p[j] > 0:
                Theta[:, i] *= (X[:, j] ** p[j])
                
    return Theta, powers

Theta, powers = polynomial_library(X, max_degree=5)

# Step 3: Implement the sparse regression solver (sequential thresholded least-squares)
def sparsify_dynamics(Theta, dX, lambda_val=0.01, max_iter=10, tol=1e-5):
    n_vars = dX.shape[1]
    n_lib = Theta.shape[1]
    Xi = np.linalg.lstsq(Theta, dX, rcond=None)[0]
    
    for it in range(max_iter):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0.0
        for ind in range(n_vars):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], dX[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0.0
            
    return Xi

Xi = sparsify_dynamics(Theta, dX, lambda_val=0.05, max_iter=15)

# Step 4: Extract and output the coefficient corresponding to the y term in the recovered dx equation.
# The state variables are x, y, z corresponding to columns 0, 1, 2 of X.
# The linear term for y has power vector [0, 1, 0].
y_power = np.array([0, 1, 0])
y_idx = -1
for i, p in enumerate(powers):
    if np.array_equal(p, y_power):
        y_idx = i
        break

candidate_result = float(Xi[y_idx, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))