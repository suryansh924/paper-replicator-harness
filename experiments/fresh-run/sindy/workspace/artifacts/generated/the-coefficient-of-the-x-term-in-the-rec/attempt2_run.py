import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Simulate the Lorenz system
def lorenz(t, state, sigma, beta, rho):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

sigma = 10.0
beta = 8.0 / 3.0
rho = 28.0
x0 = [-8.0, 7.0, 27.0]

t_start = 0.0
t_end = 20.0
dt = 0.01
t_eval = np.arange(t_start, t_end + dt, dt)

sol = solve_ivp(lorenz, [t_start, t_end], x0, args=(sigma, beta, rho), t_eval=t_eval, method='RK45', rtol=1e-12, atol=1e-12)

X = sol.y.T  # Shape: (m, 3)
t = sol.t

# Compute derivative data X_dot using finite differences matching t_eval
X_dot = np.zeros_like(X)
for i in range(3):
    X_dot[:, i] = np.gradient(X[:, i], t)

# Step 2: Construct the library matrix Theta(X) up to fifth-order polynomial terms in x, y, z
def build_library(X, degree=5):
    m, n = X.shape
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    
    library_columns = []
    feature_names = []
    
    # Constant term
    library_columns.append(np.ones(m))
    feature_names.append('1')
    
    # Generate all polynomial combinations up to given degree
    for d in range(1, degree + 1):
        for i in range(d + 1):
            for j in range(d + 1 - i):
                k = d - i - j
                if k >= 0:
                    col = (x ** i) * (y ** j) * (z ** k)
                    library_columns.append(col)
                    name = f"x^{i} y^{j} z^{k}" # just for tracking if needed
                    feature_names.append((i, j, k))
                    
    Theta = np.column_stack(library_columns)
    return Theta, feature_names

Theta, feature_names = build_library(X, degree=5)

# Step 3: Solve the sparse regression problem using sequential thresholded least-squares (STLSQ)
def sparsify_dynamics(Theta, X_dot, lambda_val, max_iter=10):
    n_samples, n_features = Theta.shape
    n_targets = X_dot.shape[1]
    
    # Initial least-squares solution
    Xi = np.linalg.pinv(Theta).dot(X_dot)
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0
            
    return Xi

lambda_val = 0.05
Xi = sparsify_dynamics(Theta, X_dot, lambda_val)

# Step 4: Extract the coefficient of the x term in the recovered dy/dt equation
# y equation is the second column of X_dot and Xi (index 1)
# The x term corresponds to degree vector (i, j, k) = (1, 0, 0)
x_index = None
for idx, name in enumerate(feature_names):
    if name == (1, 0, 0):
        x_index = idx
        break

candidate_result = float(Xi[x_index, 1])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))