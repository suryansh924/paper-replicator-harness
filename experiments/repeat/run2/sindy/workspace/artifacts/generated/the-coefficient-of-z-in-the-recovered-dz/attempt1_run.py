import json
import numpy as np
from scipy.integrate import solve_ivp
from itertools import combinations_with_replacement

# Step 1: Lorenz system simulation
def lorenz_rhs(t, state, sigma, beta, rho):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

sigma, beta, rho = 10.0, 8.0/3.0, 28.0
t_span = (0.0, 20.0)
m = 10000
t_eval = np.linspace(t_span[0], t_span[1], m)
initial_state = [-8.0, 7.0, 27.0]

sol = solve_ivp(
    lorenz_rhs, t_span, initial_state, 
    args=(sigma, beta, rho), 
    t_eval=t_eval, 
    rtol=1e-12, atol=1e-12
)

X = sol.y.T  # shape (m, 3)
# Compute analytical derivatives for each snapshot
dot_X = np.zeros_like(X)
for i in range(m):
    dot_X[i] = lorenz_rhs(t_eval[i], X[i], sigma, beta, rho)

# Step 2: Library construction up to 5th order polynomials
def build_library(X, max_degree=5):
    m, n = X.shape
    library_columns = [np.ones(m)]
    
    for degree in range(1, max_degree + 1):
        for combs in combinations_with_replacement(range(n), degree):
            col = np.prod(X[:, combs], axis=1)
            library_columns.append(col)
            
    Theta = np.column_stack(library_columns)
    return Theta

Theta = build_library(X, max_degree=5)

# Step 3: Sequential thresholded least-squares (STLSQ) sparse regression
def stlsq(Theta, dot_X, lambda_val, max_iter=10, tol=1e-5):
    # Initial least-squares solution using pseudo-inverse
    Xi = np.linalg.pinv(Theta) @ dot_X
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0.0
        
        for k in range(dot_X.shape[1]):
            nonzero_inds = ~small_inds[:, k]
            if np.any(nonzero_inds):
                # Recompute least-squares on non-zero indices
                Theta_sub = Theta[:, nonzero_inds]
                coef, _, _, _ = np.linalg.lstsq(Theta_sub, dot_X[:, k], rcond=None)
                Xi[nonzero_inds, k] = coef
                Xi[~nonzero_inds, k] = 0.0
                
    return Xi

lambda_thresh = 0.05
Xi = stlsq(Theta, dot_X, lambda_thresh)

# Step 4: Extract the coefficient of z in the dz/dt equation
# Library order: 
# index 0: 1
# index 1: x
# index 2: y
# index 3: z
# Let's verify exact index of 'z' (degree 1 for variable index 2, assuming x=0, y=1, z=2)
# Combinations for degree 1: (0,), (1,), (2,) corresponding to x, y, z.
# Thus Theta columns: 0 -> constant, 1 -> x, 2 -> y, 3 -> z.
z_col_index = 3
dz_coeffs = Xi[:, 2] # third column corresponds to dz/dt equation
candidate_result = float(dz_coeffs[z_col_index])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))