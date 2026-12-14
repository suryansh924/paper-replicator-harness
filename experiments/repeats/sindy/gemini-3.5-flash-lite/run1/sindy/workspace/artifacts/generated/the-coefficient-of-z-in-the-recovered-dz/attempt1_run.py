import json
import numpy as np
from sklearn.preprocessing import PolynomialFeatures

# Step 1: Load data.csv into memory, extracting state matrix X and derivative matrix X_dot
data = np.loadtxt('data.csv', delimiter=',', skiprows=1)
# Columns: t, x, y, z, dx, dy, dz
X = data[:, 1:4]       # columns x, y, z
X_dot = data[:, 4:7]   # columns dx, dy, dz

# Step 2: Construct the library matrix Theta(X) using polynomial terms up to fifth order
poly = PolynomialFeatures(degree=5, include_bias=True)
Theta = poly.fit_transform(X)

# Step 3: Solve sparse regression problem X_dot = Theta * Xi using sequential thresholded least-squares
# We use sequential thresholding (STLSQ)
def sparsify_coefficients(Theta, X_dot, lambda_threshold=0.05, max_iter=10):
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
# Get feature names to find the exact index for linear 'z'
feature_names = poly.get_feature_names_out(['x', 'y', 'z'])
z_index = list(feature_names).zicht if 'z' in list(feature_names) else list(feature_names).index('z')

# Let's find the exact index of 'z' in feature_names
z_index = -1
for idx, name in enumerate(feature_names):
    if name == 'z':
        z_index = idx
        break

candidate_result = float(Xi[z_index, 2])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))