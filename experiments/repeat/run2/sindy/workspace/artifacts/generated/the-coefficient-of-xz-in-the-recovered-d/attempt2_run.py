import numpy as np
from scipy.integrate import solve_ivp
from itertools import combinations_with_replacement
import json

sigma = 10.0
beta = 8.0 / 3.0
rho = 28.0

def lorenz_ode(t, state):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

t_start = 0.0
t_end = 20.0
dt = 0.01
t_eval = np.arange(t_start, t_end + 1e-9, dt)
x0 = [-8.0, 7.0, 27.0]

sol = solve_ivp(lorenz_ode, [t_start, t_end], x0, t_eval=t_eval, method='RK45', rtol=1e-12, atol=1e-12)
X = sol.y.T

X_dot = np.array([lorenz_ode(0, X[i]) for i in range(X.shape[0])])

def polynomial_library(X, max_degree=5):
    m, n = X.shape
    library_columns = []
    descriptions = []
    
    for degree in range(1, max_degree + 1):
        for indices in combinations_with_replacement(range(n), degree):
            col = np.prod(X[:, indices], axis=1)
            library_columns.append(col)
            descriptions.append(indices)
            
    Theta = np.column_stack(library_columns)
    return Theta, descriptions

Theta, feature_descriptions = polynomial_library(X, max_degree=5)

def sparsify_dynamics(Theta, X_dot, lambda_threshold, max_iter=10):
    n_samples, n_features = Theta.shape
    n_targets = X_dot.shape[1]
    
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for it in range(max_iter):
        small_inds = np.abs(Xi) < lambda_threshold
        Xi[small_inds] = 0.0
        
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0.0
            
    return Xi

lambda_threshold = 0.1
Xi = sparsify_dynamics(Theta, X_dot, lambda_threshold)

xz_index = None
for idx, desc in enumerate(feature_descriptions):
    if sorted(desc) == [0, 2]:
        xz_index = idx
        break

candidate_result = float(Xi[xz_index, 1])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))