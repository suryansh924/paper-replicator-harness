import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Numerical Integration of Lorenz System
def lorenz_deriv(t, state, sigma, beta, rho):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

t_span = (0, 20)
t_eval = np.arange(0, 20, 0.01)
initial_state = [-8.0, 7.0, 27.0]
sigma, beta, rho = 10.0, 8.0/3.0, 28.0

sol = solve_ivp(
    fun=lorenz_deriv,
    t_span=t_span,
    y0=initial_state,
    t_eval=t_eval,
    args=(sigma, beta, rho),
    method='RK45',
    rtol=1e-10,
    atol=1e-12
)

X = sol.y.T  # Shape: (m, 3)
# Compute derivative matrix X_dot using the governing equations evaluated on X
X_dot = np.zeros_like(X)
for i in range(X.shape[0]):
    x_val, y_val, z_val = X[i]
    X_dot[i, 0] = sigma * (y_val - x_val)
    X_dot[i, 1] = x_val * (rho - z_val) - y_val
    X_dot[i, 2] = x_val * y_val - beta * z_val

# Step 2: Feature Library Generation (Polynomials up to 5th degree)
def build_library(X, degree=5):
    m, n = X.shape
    # We will build polynomial features up to the specified degree
    # For 3 variables (x, y, z), let's generate combinations systematically.
    from itertools import combinations_with_replacement
    
    library_columns = []
    feature_names = []
    
    # Constant term (degree 0)
    library_columns.append(np.ones((m, 1)))
    feature_names.append("1")
    
    for d in range(1, degree + 1):
        for combo in combinations_with_replacement(range(n), d):
            # combo is a tuple of variable indices, e.g., (0, 0, 1) -> x^2 y
            col = np.prod(X[:, combo], axis=1)
            library_columns.append(col[:, np.newaxis])
            feature_names.append(combo)
            
    Theta = np.hstack(library_columns)
    return Theta, feature_names

Theta, feature_names = build_library(X, degree=5)

# Step 3: Sparse Regression Solver (Sequential Thresholded Least-Squares - STLSQ)
def sparsify_dynamics(Theta, X_dot, lambda_threshold=0.1, max_iter=10, patience=3):
    # Solve Theta * Xi = X_dot via least squares, then threshold coefficients
    n_features = Theta.shape[1]
    n_targets = X_dot.shape[1]
    
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0.0
        
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            # Least squares on active features
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0.0
            
    return Xi, feature_names

Xi, f_names = sparsify_dynamics(Theta, X_dot, lambda_threshold=0.05)

# Step 4: Coefficient Extraction and Verification
# We want the coefficient of the xz term in the second row equation (dydt, index 1)
# Variables: x=0, y=1, z=2. xz corresponds to combo (0, 2) or variable indices product x*z.
xz_combo = tuple(sorted([0, 2]))

# Find the index of xz in feature_names
xz_index = None
for idx, name in enumerate(f_names):
    if name == xz_combo:
        xz_index = idx
        break

if xz_index is not None:
    candidate_result = float(Xi[xz_index, 1])
else:
    # Fallback search by string representation or tuple matching
    candidate_result = 0.0
    for idx, name in enumerate(f_names):
        if isinstance(name, tuple) and sorted(name) == [0, 2]:
            candidate_result = float(Xi[idx, 1])
            break

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))