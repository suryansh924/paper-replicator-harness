import numpy as np
from scipy.integrate import solve_ivp
import json

# Step 1: Implement the Lorenz system ODE RHS function and solve
def lorenz(t, state):
    sigma = 10.0
    beta = 8.0 / 3.0
    rho = 28.0
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

t_span = (0.0, 20.0)
t_eval = np.arange(0.0, 20.0 + 1e-9, 0.01)
initial_state = [-8.0, 7.0, 27.0]

sol = solve_ivp(lorenz, t_span, initial_state, t_eval=t_eval, method='RK45')
X_states = sol.y.T  # shape (m, 3)

# Step 2: Construct data matrices X and X_dot
X = X_states
m = X.shape[0]
X_dot = np.zeros_like(X)
for i in range(m):
    X_dot[i, :] = lorenz(t_eval[i], X[i, :])

# Step 3: Build library matrix Theta(X) up to 5th order polynomials
def polynomial_library(X, max_degree=5):
    m, n = X.shape
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    
    library = [np.ones(m)]
    
    # Degree 1
    library.extend([x, y, z])
    
    # Higher degrees up to max_degree
    if max_degree >= 2:
        library.extend([x**2, x*y, x*z, y**2, y*z, z**2])
    if max_degree >= 3:
        library.extend([x**3, x**2*y, x**2*z, x*y**2, x*y*z, x*z**2, y**3, y**2*z, y*z**2, z**3])
    if max_degree >= 4:
        for d in range(4 + 1):
            for cx in range(d + 1):
                for cy in range(d - cx + 1):
                    cz = d - cx - cy
                    if d >= 4:
                        library.append((x**cx) * (y**cy) * (z**cz))
    if max_degree >= 5:
        for d in range(5 + 1):
            for cx in range(d + 1):
                for cy in range(d - cx + 1):
                    cz = d - cx - cy
                    if d >= 5:
                        library.append((x**cx) * (y**cy) * (z**cz))
                        
    # Let's cleanly generate all terms up to max_degree systematically using itertools or simple loops
    pass

# A cleaner systematic generator for polynomial library up to max_degree
from itertools import combinations_with_replacement

def build_library(X, max_degree=5):
    m, n = X.shape
    cols = [np.ones(m)]
    
    # Generate all combinations of variables for degrees 1 to max_degree
    for deg in range(1, max_degree + 1):
        for combo in combinations_with_replacement(range(n), deg):
            col = np.ones(m)
            for var_idx in combo:
                col *= X[:, var_idx]
            cols.append(col)
            
    Theta = np.column_stack(cols)
    return Theta, cols

Theta, cols = build_library(X, max_degree=5)

# Find index corresponding to terms to name them if needed, or identify xz in Theta
# Let's inspect library construction order:
# Degree 1: x (col 1), y (col 2), z (col 3)
# Degree 2: x^2, x*y, x*z, y^2, yz, z^2 ...
# Let's find exactly which column corresponds to 'xz' (i.e. x^1 * z^1)
# Let's explicitly check column names or indices by re-generating with tracking:
feature_names = ['1']
for deg in range(1, 6):
    for combo in combinations_with_replacement(range(3), deg):
        name = ''
        for v in combo:
            name += ['x', 'y', 'z'][v]
        feature_names.append(name)

xz_idx = feature_names.index('xz')

# Step 4: Implement sequential thresholded least-squares (STLSQ)
def sparsify_dynamics(Theta, X_dot, lambda_val):
    xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    n_features = Theta.shape[1]
    n_targets = X_dot.shape[1]
    
    for iteration in range(10):
        small_inds = np.abs(xi) < lambda_val
        xi[small_inds] = 0.0
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.any(big_inds):
                xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
                xi[~big_inds, ind] = 0.0
    return xi

lambda_val = 0.05
Xi = sparsify_dynamics(Theta, X_dot, lambda_val)

# Step 5: Extract the numeric value of the coefficient of the xz term in the second column vector (xi_2)
xi_2 = Xi[:, 1]
candidate_result = float(xi_2[xz_idx])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))