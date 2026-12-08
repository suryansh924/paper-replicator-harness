import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Implement the Lorenz system simulator
def lorenz_deriv(t, state, sigma, beta, rho):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

sigma = 10.0
beta = 8.0 / 3.0
rho = 28.0
x0, y0, z0 = -8.0, 7.0, 27.0

t_start = 0.0
t_end = 20.0
dt = 0.01
t_eval = np.arange(t_start, t_end + dt, dt)

sol = solve_ivp(
    fun=lambda t, s: lorenz_deriv(t, s, sigma, beta, rho),
    t_span=(t_start, t_end),
    y0=[x0, y0, z0],
    t_eval=t_eval,
    method='RK45',
    rtol=1e-8,
    atol=1e-8
)

X_states = sol.y.T  # shape (N, 3)
# Compute derivatives using the equations directly at the evaluated states
X_dot = np.zeros_like(X_states)
for i in range(X_states.shape[0]):
    x, y, z = X_states[i]
    X_dot[i, 0] = sigma * (y - x)
    X_dot[i, 1] = x * (rho - z) - y
    X_dot[i, 2] = x * y - beta * z

# Step 2: Construct the library evaluation function (polynomials up to 5th order)
def build_library(X, max_degree=5):
    n_samples, n_features = X.shape
    # Generate combinations of powers up to max_degree
    from itertools import combinations_with_replacement
    
    library_columns = []
    feature_names = []
    
    # Constant term
    library_columns.append(np.ones(n_samples))
    
    # 1 to max_degree terms
    for degree in range(1, max_degree + 1):
        for combo in combinations_with_replacement(range(n_features), degree):
            # combo is a tuple of variable indices, e.g., (0, 1) means x * y
            col = np.prod(X[:, combo], axis=1)
            library_columns.append(col)
            
    Theta = np.column_stack(library_columns)
    return Theta

Theta = build_library(X_states, max_degree=5)

# Step 3: Implement the sparse regression solver (Sequential Thresholded Least-Squares)
def sparsify_dynamics(Theta, X_dot, lambda_threshold, max_iter=10, strip_empty=False):
    n_samples, n_basis = Theta.shape
    n_targets = X_dot.shape[1]
    
    # Initial least-squares fit
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for it in range(max_iter):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0.0
        
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            # Least squares on non-zero coefficients
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0.0
            
    return Xi

lambda_threshold = 0.05
Xi = sparsify_dynamics(Theta, X_dot, lambda_threshold)

# Step 4: Extract the coefficient corresponding to the z term in the third row equation (dz/dt)
# Find the index of 'z' in the library.
# The library construction order:
# Degree 0: 1
# Degree 1: x (index 0), y (index 1), z (index 2) -> column indices in Theta will be 1, 2, 3 respectively.
# Let's verify by reconstructing the feature names or finding the exact index for 'z'.
# Let's recreate feature descriptions to be absolutely sure.
from itertools import combinations_with_replacement
feature_indices = [None]
for degree in range(1, 6):
    for combo in combinations_with_replacement(range(3), degree):
        feature_indices.append(combo)

# We want the term corresponding to just z, which is combo (2,)
z_col_idx = None
for idx, combo in enumerate(feature_indices):
    if combo == (2,):
        z_col_idx = idx
        break

candidate_result = float(Xi[z_col_idx, 2])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))