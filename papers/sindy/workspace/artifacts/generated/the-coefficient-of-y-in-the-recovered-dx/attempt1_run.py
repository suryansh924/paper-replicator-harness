import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Simulate Lorenz trajectory
sigma = 10.0
beta = 8.0 / 3.0
rho = 28.0
x0 = [-8.0, 7.0, 27.0]

dt = 0.001
t_span = (0.0, 20.0)
t_eval = np.arange(t_span[0], t_span[1], dt)

def lorenz(t, state):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

sol = solve_ivp(lorenz, t_span, x0, t_eval=t_eval, method='RK45', rtol=1e-10, atol=1e-10)
X = sol.y.T  # Shape (m, 3): columns are x, y, z
m = X.shape0 if hasattr(X, 'shape0') else X.shape[0]

# Compute time derivatives analytically from states for clean regression
X_dot = np.zeros_like(X)
for i in range(m):
    x, y, z = X[i]
    X_dot[i, 0] = sigma * (y - x)
    X_dot[i, 1] = x * (rho - z) - y
    X_dot[i, 2] = x * y - beta * z

# Step 2: Construct feature library (up to 5th order polynomials)
def build_library(X, max_degree=5):
    m, n = X.shape
    # Count how many terms in total
    # For n=3, up to degree 5: combination with repetition C(n + d, d) summed
    from itertools import combinations_with_replacement
    
    library_columns = [np.ones(m)]
    for d in range(1, max_degree + 1):
        for combo in combinations_with_replacement(range(n), d):
            col = np.prod(X[:, combo], axis=1)
            library_columns.append(col)
            
    Theta = np.column_stack(library_columns)
    return Theta

Theta = build_library(X, max_degree=5)

# Step 3: Solve sparse regression using sequential thresholded least-squares (STLSQ)
def sparsify_dynamics(Theta, X_dot, lambda_threshold=0.1, max_iter=10, tol=1e-5):
    n_features = Theta.shape[1]
    n_states = X_dot.shape[1]
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0.0
        for ind in range(n_states):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)
            Xi[~big_inds, ind] = 0.0
    return Xi

Xi = sparsify_dynamics(Theta, X_dot, lambda_threshold=0.05)

# Step 4: Extract coefficient value
# The equations are:
# dx/dt = sigma(y - x) => sigma*y - sigma*x
# dy/dt = x(rho - z) - y => rho*x - x*z - y
# dz/dt = xy - beta*z
# Wait, let's identify which column corresponds to y in the second equation (dy/dt, index 1).
# The library construction order:
# 0: 1
# 1: x
# 2: y
# 3: z
# Let's verify by inspecting Theta columns or finding the index where feature is 'y'.
# Let's explicitly find the index for 'y' (which is the linear term for state 1).
# In combinations_with_replacement:
# d=1: (0,), (1,), (2,) corresponding to x, y, z.
# So index 0 is constant, index 1 is x, index 2 is y, index 3 is z.
# Wait, let's check the spec for target:
# "Claim: the coefficient of y in the recovered dx/dt equation for the Lorenz system equals 10"
# Wait! Read the target carefully:
# "Claim: the coefficient of y in the recovered dx/dt equation for the Lorenz system equals 10 (i.e. sigma, the canonical Lorenz parameter)"
# Wait, the equation for dx/dt is:
# dx/dt = sigma*y - sigma*x
# So the coefficient of y in the dx/dt equation (index 0 of X_dot) is +sigma = +10.
# Let's check the wording in the target vs build order:
# "determine the coefficient vector xi_2 for the dy equation" in build order step 3, 
# but the target specifies "the coefficient of y in the recovered dx/dt equation".
# Let's extract from dx/dt equation (Xi[:, 0]) for the feature 'y' (which is index 2).
# Let's verify which index corresponds to 'y':
# Theta column 0: 1
# Theta column 1: x
# Theta column 2: y
# Theta column 3: z
# So coefficient of y in dx/dt is Xi[2, 0] or Xi[2, 1]? 
# Wait, dx/dt = -sigma*x + sigma*y. 
# So for dx/dt (Xi[:, 0]), coefficient of x is -10, coefficient of y is +10.
# Let's check both or get the exact value for y in dx/dt:
candidate_result = float(Xi[2, 0])

import json
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))