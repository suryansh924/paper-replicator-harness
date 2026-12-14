import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Simulate the canonical chaotic Lorenz system using solve_ivp
sigma = 10.0
beta = 8.0 / 3.0
rho = 28.0
x0 = [-8.0, 7.0, 27.0]

dt = 0.001
t_start = 0.0
t_end = 50.0
t_eval = np.arange(t_start, t_end, dt)

def lorenz(t, state):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

sol = solve_ivp(lorenz, [t_start, t_end], x0, t_eval=t_eval, method='RK45', rtol=1e-12, atol=1e-12)
X_states = sol.y.T  # Shape (N, 3)

# Compute true derivatives at these states
N_samples = X_states.shape[0]
X_dot = np.zeros_like(X_states)
for i in range(N_samples):
    x, y, z = X_states[i]
    X_dot[i, 0] = sigma * (y - x)
    X_dot[i, 1] = x * (rho - z) - y
    X_dot[i, 2] = x * y - beta * z

# Step 2: Construct feature library Theta(X) up to 5th order
def build_library(X, max_degree=5):
    n_samples, n_features = X.shape
    
    # Generate polynomial combinations up to max_degree
    from itertools import combinations_with_replacement
    
    library_columns = [np.ones((n_samples,))]
    
    # Linear and higher powers / interactions
    for degree in range(1, max_degree + 1):
        for comb in combinations_with_replacement(range(n_features), degree):
            col = np.prod(X[:, comb], axis=1)
            library_columns.append(col)
            
    Theta = np.column_stack(library_columns)
    return Theta

Theta = build_library(X_states, max_degree=5)

# Step 3: Implement sparse regression (Sequential Thresholded Least Squares - STLSQ)
def sparsify_dynamics(Theta, X_dot, lambda_sparse=0.02, max_iter=10, threshold=0.1):
    # Solve Theta * Xi = X_dot using least squares initially
    Xi = np.linalg.pinv(Theta).dot(X_dot)
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < threshold
        Xi[small_inds] = 0.0
        for ind in range(X_dot.shape[1]):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
    return Xi

Xi = sparsify_dynamics(Theta, X_dot, threshold=0.1)

# Step 4: Write out the entry corresponding to the coefficient of the y term in the first row equation (dx/dt)
# The library construction order:
# Index 0: 1 (constant)
# Index 1: x
# Index 2: y
# Index 3: z
# ...
# Let's verify feature indices:
# combinations_with_replacement(3, 1) -> (0,), (1,), (2,) corresponding to x, y, z.
# So index 0 is constant, index 1 is x, index 2 is y.
# Let's check explicitly by finding the index where the feature is purely 'y'.

from itertools import combinations_with_replacement
feature_names = ['1']
for degree in range(1, 6):
    for comb in combinations_with_replacement(range(3), degree):
        name = ''.join(['x', 'y', 'z'][c] for c in comb)
        feature_names.append(name)

y_index = feature_names.index('y')
candidate_result = float(Xi[y_index, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))