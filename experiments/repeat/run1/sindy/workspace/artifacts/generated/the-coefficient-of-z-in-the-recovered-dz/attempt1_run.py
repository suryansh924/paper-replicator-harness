import numpy as np
from scipy.integrate import solve_ivp
import json

sigma = 10.0
beta = 8.0 / 3.0
rho = 28.0
x0 = np.array([-8.0, 7.0, 27.0])

def lorenz_rhs(t, state):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

dt = 0.001
t_start = 0.0
t_end = 25.0
t_eval = np.arange(t_start, t_end, dt)

sol = solve_ivp(lorenz_rhs, [t_start, t_end], x0, t_eval=t_eval, method='RK45', rtol=1e-12, atol=1e-12)
X_states = sol.y.T 

X = X_states[:-1, :]
X_dot = np.zeros_like(X)
for i in range(X.shape[0]):
    X_dot[i] = lorenz_rhs(t_eval[i], X[i])

def build_library(X, poly_order=5):
    n_samples, n_features = X.shape
    library = [np.ones(n_samples)]
    
    for i in range(n_features):
        library.append(X[:, i])
        
    if poly_order >= 2:
        for i in range(n_features):
            for j in range(i, n_features):
                library.append(X[:, i] * X[:, j])
                
    if poly_order >= 3:
        for i in range(n_features):
            for j in range(i, n_features):
                for k in range(j, n_features):
                    library.append(X[:, i] * X[:, j] * X[:, k])
                    
    if poly_order >= 4:
        for i in range(n_features):
            for j in range(i, n_features):
                for k in range(j, n_features):
                    for l in range(k, n_features):
                        library.append(X[:, i] * X[:, j] * X[:, k] * X[:, l])
                        
    if poly_order >= 5:
        for i in range(n_features):
            for j in range(i, n_features):
                for k in range(j, n_features):
                    for l in range(k, n_features):
                        for m in range(l, n_features):
                            library.append(X[:, i] * X[:, j] * X[:, k] * X[:, l] * X[:, m])
                            
    return np.vstack(library).T

Theta = build_library(X, poly_order=5)

def sparsify_dynamics(Theta, X_dot, lambda_val, n_iterations):
    n_samples, n_basis = Theta.shape
    _, n_states = X_dot.shape
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(n_iterations):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0
        for ind in range(n_states):
            big_inds = ~small_inds[:, ind]
            if np.any(big_inds):
                Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
    return Xi

Xi = sparsify_dynamics(Theta, X_dot, lambda_val=0.05, n_iterations=10)

feature_names = ['1'] + ['x', 'y', 'z']
# Reconstruct feature names corresponding to library construction order
# Order for poly 5:
# 1, x, y, z
# x^2, xy, xz, y^2, yz, z^2
# x^3, x^2y, x^2z, xy^2, xyz, xz^2, y^3, y^2z, yz^2, z^3
# and so on...
# Let's dynamically find the index of 'z' in the library.
# The library columns correspond to each term.
# Let's inspect library construction:
# index 0: 1
# index 1: x
# index 2: y
# index 3: z

z_index = 3
candidate_result = float(Xi[z_index, 2])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))