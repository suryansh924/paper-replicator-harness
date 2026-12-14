import json
import numpy as np

# Step 1: Load data.csv into memory, parsing columns for x, y, z, dx, dy, dz
data = np.loadtxt('data.csv', delimiter=',', skiprows=1)
# Columns are assumed: t, x, y, z, dx, dy, dz
# Let's check headers / columns. The spec says: header row t,x,y,z,dx,dy,dz
# So indices are:
# 0: t
# 1: x
# 2: y
# 3: z
# 4: dx (x_dot)
# 5: dy (y_dot)
# 6: dz (z_dot)

X = data[:, 1:4]       # columns x, y, z
X_dot = data[:, 4:7]   # columns dx, dy, dz

# Step 2: Build the library matrix Theta(X) up to fifth-order polynomials
# Polynomial library up to degree 5 for 3 variables (x, y, z)
n_samples, n_features = X.shape

def build_library(X, max_degree=5):
    n_samples, n_features = X.shape
    library = [np.ones((n_samples, 1))]
    
    # Degree 1
    library.append(X)
    
    # Helper to generate combinations
    from itertools import combinations_with_replacement
    
    for d in range(2, max_degree + 1):
        combs = list(combinations_with_replacement(range(n_features), d))
        col_list = []
        for c in combs:
            col = np.prod(X[:, c], axis=1, keepdims=True)
            col_list.append(col)
        library.append(np.hstack(col_list))
        
    return np.hstack(library)

Theta = build_library(X, max_degree=5)

# Step 3: Perform sparse regression (sequential thresholded least-squares)
def sparsify_dynamics(Theta, X_dot, lambda_val=0.1, max_iter=10, tol=1e-5):
    n_samples, n_terms = Theta.shape
    n_targets = X_dot.shape[1]
    
    # Initial least-squares fit
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for it in range(max_iter):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0
        
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            # Least squares on remaining active terms
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0
            
    return Xi

Xi = sparsify_dynamics(Theta, X_dot, lambda_val=0.1)

# Step 4: Extract the scalar coefficient corresponding to the z term in the z_dot equation
# The third column vector xi_3 corresponds to z_dot (since columns are x_dot, y_dot, z_dot).
# Let's verify feature indices in Theta.
# Theta columns order:
# 1 (constant)
# x, y, z (degree 1)
# x^2, xy, xz, y^2, yz, z^2 (degree 2)
# ... and so on.
# Specifically, the linear terms are at indices 1, 2, 3 corresponding to x, y, z.
# Let's double check by finding the exact index of 'z' in the library terms:
# Degree 1: index 1 is x, index 2 is y, index 3 is z.

z_term_index = 3 # column corresponding to 'z' in Theta
candidate_result = float(Xi[z_term_index, 2])  # 3rd column of Xi is for z_dot (index 2)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))