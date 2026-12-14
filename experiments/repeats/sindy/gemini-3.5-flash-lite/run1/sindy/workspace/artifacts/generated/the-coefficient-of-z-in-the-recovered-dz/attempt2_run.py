import json
import numpy as np

# Step 1: Load data.csv into memory, extracting state matrix X (x, y, z) and derivative matrix X_dot (dx, dy, dz)
data = np.loadtxt('data.csv', delimiter=',', skiprows=1)
X = data[:, 1:4]       # columns x, y, z
X_dot = data[:, 4:7]   # columns dx, dy, dz

# Step 2: Construct the library matrix Theta(X) containing polynomial terms up to fifth order
# Without scikit-learn, we manually generate polynomial features up to degree 5 for 3 variables (x, y, z).
def get_polynomial_features(X, degree=5):
    n_samples, n_features = X.shape
    features = [np.ones((n_samples, 1))]
    
    # We can use recursion or combinations with replacement to generate all multi-indices
    from itertools import combinations_with_replacement
    
    for d in range(1, degree + 1):
        for c in combinations_with_replacement(range(n_features), d):
            # c is a tuple of indices representing the variables multiplied together
            feat = np.prod(X[:, c], axis=1, keepdims=True)
            features.append(feat)
            
    return np.hstack(features), c  # just returning the stacked array

Theta, _ = get_polynomial_features(X, degree=5)

# To map indices correctly, let's also generate the feature descriptions or use known ordering.
# sklearn's PolynomialFeatures with include_bias=True generates features in degree-lexicographical order:
# For degree 5 and 3 variables (x, y, z):
# Let's reproduce the exact feature names of PolynomialFeatures(degree=5, include_bias=True) for ['x', 'y', 'z']
from itertools import combinations_with_replacement

feature_names = []
feature_tuples = []
for d in range(6):
    for c in combinations_with_replacement(range(3), d):
        # c is a tuple of variable indices
        # Count occurrences of 0, 1, 2 to form name
        deg_x = c.count(0)
        deg_y = c.count(1)
        deg_z = c.count(2)
        feature_tuples.append((deg_x, deg_y, deg_z))

# Find the index of linear 'z' (which is deg_x=0, deg_y=0, deg_z=1)
z_index = feature_tuples.index((0, 0, 1))

# Step 3: Solve the sparse regression problem X_dot = Theta * Xi using sequential thresholded least-squares
def sparsify_coefficients(Theta, X_dot, lambda_threshold=0.1, max_iter=15):
    n_features = Theta.shape[1]
    n_targets = X_dot.shape[1]
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0.0
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.any(big_inds):
                Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
                Xi[~big_inds, ind] = 0.0
    return Xi

Xi = sparsify_coefficients(Theta, X_dot, lambda_threshold=0.1, max_iter=15)

# Step 4: Extract the coefficient corresponding to the z term in the third row equation (dz/dt)
candidate_result = float(Xi[z_index, 2])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))