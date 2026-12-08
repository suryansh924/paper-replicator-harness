import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Implement the Lorenz system ODE RHS and numerical simulation
def lorenz_ode(t, state, sigma, beta, rho):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

sigma = 10.0
beta = 8.0 / 3.0
rho = 28.0
x0, y0, z0 = -8.0, 7.0, 27.0

t_span = (0.0, 20.0)
t_eval = np.arange(0.0, 20.01, 0.01)

sol = solve_ivp(
    lorenz_ode,
    t_span,
    [x0, y0, z0],
    args=(sigma, beta, rho),
    t_eval=t_eval,
    method='RK45',
    rtol=1e-8,
    atol=1e-8
)

X = sol.y.T  # Shape: (2001, 3)

# Compute derivatives numerically using central differences (or matches ODE RHS at evaluation points)
# To be consistent with SINDy, we can evaluate the RHS directly at the simulated states X:
m, n = X.shape
X_dot = np.zeros_like(X)
for i in range(m):
    X_dot[i] = lorenz_ode(t_eval[i], X[i], sigma, beta, rho)

# Step 2: Implement the library builder function for polynomial features up to 5th order
def build_library(X, degree=5):
    m, n = X.shape
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    
    library = [np.ones(m)]
    
    # Linear
    for i in range(n):
        library.append(X[:, i])
        
    # Quadratic
    if degree >= 2:
        for i in range(n):
            for j in range(i, n):
                library.append(X[:, i] * X[:, j])
                
    # Cubic
    if degree >= 3:
        for i in range(n):
            for j in range(i, n):
                for k in range(j, n):
                    library.append(X[:, i] * X[:, j] * X[:, k])
                    
    # Quartic
    if degree >= 4:
        for i in range(n):
            for j in range(i, n):
                for k in range(j, n):
                    for l in range(k, n):
                        library.append(X[:, i] * X[:, j] * X[:, k] * X[:, l])
                        
    # Quintic
    if degree >= 5:
        for i in range(n):
            for j in range(i, n):
                for k in range(j, n):
                    for l in range(k, n):
                        for p in range(l, n):
                            library.append(X[:, i] * X[:, j] * X[:, k] * X[:, l] * X[:, p])
                            
    Theta = np.column_stack(library)
    return Theta

Theta = build_library(X, degree=5)

# Step 3: Implement sequential thresholded least-squares sparse regression solver (STLSQ)
def sparsify_dynamics(Theta, X_dot, lambda_val, max_iter=10, tol=1e-5):
    n_samples, n_features = Theta.shape
    n_targets = X_dot.shape[1]
    
    # Initial least-squares solution
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for it in range(max_iter):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0.0
        
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            # Solve least-squares only for columns with active coefficients
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0.0
            
    return Xi

lambda_threshold = 0.1
Xi = sparsify_dynamics(Theta, X_dot, lambda_threshold)

# Step 4: Extract and output the numerical value of the coefficient corresponding to the xy term in dz/dt
# Let's verify feature names or find the index of 'xy' in Theta for the third row equation (dz/dt is index 2).
# Let's reconstruct feature names to be certain which index corresponds to 'xy'.
def get_feature_names(n=3, degree=5):
    # Generates names in the exact order of build_library
    vars = ['x', 'y', 'z']
    names = ['1']
    for i in range(n):
        names.append(vars[i])
    if degree >= 2:
        for i in range(n):
            for j in range(i, n):
                names.append(f"{vars[i]}{vars[j]}")
    if degree >= 3:
        for i in range(n):
            for j in range(i, n):
                for k in range(j, n):
                    names.append(f"{vars[i]}{vars[j]}{vars[k]}")
    if degree >= 4:
        for i in range(n):
            for j in range(i, n):
                for k in range(j, n):
                    for l in range(k, n):
                        names.append(f"{vars[i]}{vars[j]}{vars[k]}{vars[l]}")
    if degree >= 5:
        for i in range(n):
            for j in range(i, n):
                for k in range(j, n):
                    for l in range(k, n):
                        for p in range(l, n):
                            names.append(f"{vars[i]}{vars[j]}{vars[k]}{vars[l]}{vars[p]}")
    return names

feature_names = get_feature_names(n=3, degree=5)
xy_idx = feature_names.index('xy')

# Third row equation is dz/dt (index 2 in X_dot)
candidate_result = float(Xi[xy_idx, 2])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))