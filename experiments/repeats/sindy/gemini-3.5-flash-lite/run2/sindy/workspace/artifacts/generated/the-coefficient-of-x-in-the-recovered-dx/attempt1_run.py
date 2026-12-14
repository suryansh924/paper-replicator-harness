import json
import numpy as np
from scipy.special import comb

# Step 1: Load data.csv into memory
data = np.genfromtxt('data.csv', delimiter=',', names=True)
t = data['t']
x = data['x']
y = data['y']
z = data['z']
dx = data['dx']
dy = data['dy']
dz = data['dz']

X = np.column_stack((x, y, z))
X_dot = np.column_stack((dx, dy, dz))

# Step 2: Construct the library matrix Theta(X) up to 5th degree
def build_library(X, max_degree=5):
    n_samples, n_features = X.shape
    library = [np.ones((n_samples, 1))]
    
    # 1st to 5th degree polynomial features
    for degree in range(1, max_degree + 1):
        # Generate all combinations with replacement
        from itertools import combinations_with_replacement
        for indices in combinations_with_replacement(range(n_features), degree):
            term = np.prod(X[:, indices], axis=1, keepdims=True)
            library.append(term)
            
    return np.hstack(library)

Theta = build_library(X, max_degree=5)

# Step 3: Perform sparse regression via sequential thresholded least-squares (STLSQ)
def sparsify_coefficients(Theta, X_dot, lambda_threshold):
    n_targets = X_dot.shape[1]
    n_features = Theta.shape[1]
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(10):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.any(big_inds):
                Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
                Xi[~big_inds, ind] = 0
            else:
                Xi[:, ind] = 0
    return Xi

# We need to tune the threshold appropriately to isolate the true active terms.
# Let's try a reasonable threshold, e.g., 0.1, or scan for sparse solutions.
# For Lorenz, standard SINDy uses a threshold like 0.05 or 0.1.
lambda_threshold = 0.05
Xi = sparsify_coefficients(Theta, X_dot, lambda_threshold)

# Step 4: Extract the coefficient corresponding to the x term in the first column vector xi_1
# Let's inspect the feature names corresponding to Theta columns to locate 'x'.
# Theta columns:
# 0: 1
# 1: x
# 2: y
# 3: z
# ...
# Therefore, index 1 corresponds to the linear term 'x'.
candidate_result = float(Xi[1, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))