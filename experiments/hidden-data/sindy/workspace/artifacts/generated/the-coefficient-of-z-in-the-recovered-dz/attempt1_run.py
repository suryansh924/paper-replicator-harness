import json
import numpy as np

# Step 1: Data Loading Module
# Load data.csv into memory and extract state matrix X (x, y, z) and derivative matrix dX (dx, dy, dz)
data = np.loadtxt('data.csv', delimiter=',', skiprows=1)
# Columns: t, x, y, z, dx, dy, dz
# Let's inspect the columns
# index 0: t
# indices 1, 2, 3: x, y, z
# indices 4, 5, 6: dx, dy, dz
X = data[:, 1:4]
dX = data[:, 4:7]

# Step 2: Library Construction Module
# Build candidate function library Theta(X) up to fifth-order polynomials in x, y, z
def build_library(X, max_degree=5):
    n_samples, n_features = X.shape
    # We will generate polynomial combinations up to max_degree
    # Let's list all multi-indices for degrees 0 to max_degree
    powers = [[]]
    for d in range(1, max_degree + 1):
        # generate all combinations of non-negative integers summing to d for n_features variables
        def gen_combinations(n_vars, degree):
            if n_vars == 1:
                yield (degree,)
            else:
                for i in range(degree + 1):
                    for rest in gen_combinations(n_vars - 1, degree - i):
                        yield (i,) + rest
        for p in gen_combinations(n_features, d):
            powers.append(p)
            
    # Construct Theta
    theta_cols = []
    for p in powers:
        col = np.ones(n_samples)
        for var_idx, pow_val in enumerate(p):
            if pow_val > 0:
                col = col * (X[:, var_idx] ** pow_val)
        theta_cols.append(col)
        
    Theta = np.column_stack(theta_cols)
    return Theta, powers

Theta, powers = build_library(X, max_degree=5)

# Step 3: Sparse Regression / Optimization Module
# Sequential thresholded least-squares (STLSQ) algorithm as standard in SINDy
def sparsify_dynamics(Theta, dX, lambda_threshold=0.1, max_iter=10, tol=1e-5):
    n_samples, n_lib = Theta.shape
    n_targets = dX.shape[1]
    
    # Initial least-squares fit
    Xi = np.linalg.lstsq(Theta, dX, rcond=None)[0]
    
    for iter in range(max_iter):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            # Least squares on non-zero terms
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], dX[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0
            
    return Xi

# Use a reasonable threshold for SINDy
Xi = sparsify_dynamics(Theta, dX, lambda_threshold=0.05)

# Step 4: Target Extraction Step
# Extract the scalar coefficient corresponding to the linear z term in the third row equation (dz/dt)
# The third row equation corresponds to column index 2 of Xi (0-indexed: 0 -> dx, 1 -> dy, 2 -> dz)
# The linear z term corresponds to power tuple (0, 0, 1) if X corresponds to (x, y, z)
z_power_index = None
for idx, p in enumerate(powers):
    if p == (0, 0, 1):
        z_power_index = idx
        break

if z_power_index is not None:
    candidate_result = float(Xi[z_power_index, 2])
else:
    # Fallback search by name/structure if needed, but (0,0,1) is exactly linear z
    candidate_result = 0.0

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))