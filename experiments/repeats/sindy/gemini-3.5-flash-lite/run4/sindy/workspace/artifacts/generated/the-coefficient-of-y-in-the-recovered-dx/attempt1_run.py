import json
import numpy as np

# Step 1: Load data.csv to obtain time series matrices X and dX
data = np.genfromtxt('data.csv', delimiter=',', names=True)
t = data['t']
x = data['x']
y = data['y']
z = data['z']
dx = data['dx']
dy = data['dy']
dz = data['dz']

X = np.column_stack((x, y, z))
dX = np.column_stack((dx, dy, dz))

# Step 2: Construct the full polynomial feature library matrix Theta(X) up to fifth order
def polynomial_library(X, max_degree=5):
    n_samples, n_features = X.shape
    # We will build list of features incrementally
    features = [np.ones(n_samples)]
    
    # Degree 1
    for i in range(n_features):
        features.append(X[:, i])
        
    # Degree 2
    for i in range(n_features):
        for j in range(i, n_features):
            features.append(X[:, i] * X[:, j])
            
    # Degree 3
    for i in range(n_features):
        for j in range(i, n_features):
            for k in range(j, n_features):
                features.append(X[:, i] * X[:, j] * X[:, k])
                
    # Degree 4
    for i in range(n_features):
        for j in range(i, n_features):
            for k in range(j, n_features):
                for l in range(k, n_features):
                    features.append(X[:, i] * X[:, j] * X[:, k] * X[:, l])
                    
    # Degree 5
    for i in range(n_features):
        for j in range(i, n_features):
            for k in range(j, n_features):
                for l in range(k, n_features):
                    for m in range(l, n_features):
                        features.append(X[:, i] * X[:, j] * X[:, k] * X[:, l] * X[:, m])
                        
    return np.column_stack(features)

Theta = polynomial_library(X, max_degree=5)

# Step 3: Solve the sparse regression problem dX = Theta(X)Xi using sequential thresholded least-squares (STLSQ)
def sparsify_coefficients(Theta, dX, lambda_threshold=0.1, max_iter=10, tolerance=1e-5):
    n_features = Theta.shape[1]
    n_targets = dX.shape[1]
    
    # Initial least-squares solution
    Xi = np.linalg.lstsq(Theta, dX, rcond=None)[0]
    
    for it in range(max_iter):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0
        
        for k in range(n_targets):
            big_inds = ~small_inds[:, k]
            # Ensure we don't zero out everything
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, k] = np.linalg.lstsq(Theta[:, big_inds], dX[:, k], rcond=None)[0]
            Xi[~big_inds, k] = 0
            
    return Xi

Xi = sparsify_coefficients(Theta, dX, lambda_threshold=0.1)

# Step 4: Extract the coefficient corresponding to the y term (or y-x mapping) in the recovered dx equation (first column xi_1)
# Let's inspect the feature names for the linear terms:
# features[0] = 1
# features[1] = x
# features[2] = y
# features[3] = z
# The spec states: "extract the coefficient multiplying the (y - x) or individual y term in xi_1"
# In the standard Lorenz system, dx/dt = sigma * y - sigma * x.
# Therefore, the coefficient of y in dx/dt is sigma, and the coefficient of x is -sigma.
# Let's extract the coefficient of y, which corresponds to index 2 in the feature list (features[2] is y).
candidate_result = float(Xi[2, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))