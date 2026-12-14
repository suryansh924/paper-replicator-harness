import json
import numpy as np

# Step 1: Load data.csv and extract state matrix X and derivative matrix X_dot
data = np.loadtxt("data.csv", delimiter=",", skiprows=1)
# Columns: t, x, y, z, dx, dy, dz
X = data[:, 1:4]      # x, y, z
X_dot = data[:, 4:7]  # dx, dy, dz

# Step 2: Construct the polynomial library matrix Theta(X) up to fifth order
# For 3 variables (x, y, z), generate all combinations of powers summing up to 5.
def get_library_columns(X, max_degree=5):
    n_samples, n_features = X.shape
    library = [np.ones((n_samples, 1))]  # Constant term
    
    # Generate degrees recursively or via iteration
    from itertools import combinations_with_replacement
    
    for degree in range(1, max_degree + 1):
        # Generate all combinations of feature indices with replacement of size 'degree'
        for combs in combinations_with_replacement(range(n_features), degree):
            # combs is a tuple of indices, e.g., (0, 1) for x*y
            col = np.prod(X[:, combs], axis=1, keepdims=True)
            library.append(col)
            
    return np.hstack(library)

Theta = get_library_columns(X, max_degree=5)

# Step 3: Perform sparse regression (STLSQ) for the first row equation (dx/dt)
# Lambda threshold as per Assumptions spec
lambda_threshold = 0.1

def stlsq(Theta, dx, threshold, max_iter=10, tol=1e-5):
    # Initial OLS solution
    # xi = (Theta^T Theta)^(-1) Theta^T dx
    xi, _, _, _ = np.linalg.lstsq(Theta, dx, rcond=None)
    
    for _ in range(max_iter):
        small_inds = np.abs(xi) < threshold
        xi[small_inds] = 0.0
        
        # Re-solve for non-zero indices
        big_inds = ~small_inds
        if np.sum(big_inds) == 0:
            # If all coefficients are thresholded to zero, break or keep
            break
            
        xi_new = np.zeros_like(xi)
        xi_new[big_inds], _, _, _ = np.linalg.lstsq(Theta[:, big_inds], dx, rcond=None)
        
        if np.max(np.abs(xi_new - xi)) < tol:
            xi = xi_new
            break
        xi = xi_new
        
    return xi

dx = X_dot[:, 0]
xi_1 = stlsq(Theta, dx, lambda_threshold)

# Step 4: Extract the scalar value corresponding to the coefficient of the linear term x in dx/dt
# Library construction order:
# Degree 0: constant (1 term)
# Degree 1: x, y, z (3 terms: indices 1, 2, 3)
# Specifically, index 1 corresponds to x.
x_coeff_index = 1
candidate_result = float(xi_1[x_coeff_index])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))