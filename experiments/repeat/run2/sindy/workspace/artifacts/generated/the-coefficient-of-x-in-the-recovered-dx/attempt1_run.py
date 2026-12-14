import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Lorenz system numerical integrator
sigma = 10.0
beta = 8.0 / 3.0
rho = 28.0
x0 = [-8.0, 7.0, 27.0]

def lorenz(t, state):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

t_span = (0.0, 20.0)
t_eval = np.arange(0.0, 20.0, 0.01)
sol = solve_ivp(lorenz, t_span, x0, t_eval=t_eval, method='RK45')

# Step 2: Construct data matrices X and X_dot
X = sol.y.T  # shape (m, 3)
m = X.shape[0]
X_dot = np.zeros_like(X)
for i in range(m):
    X_dot[i] = lorenz(sol.t[i], X[i])

# Step 3: Build polynomial feature library Theta(X) up to 5th order
def build_library(X, max_degree=5):
    m, n = X.shape
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    
    library = [np.ones(m)]
    
    # Linear
    library.extend([x, y, z])
    
    if max_degree >= 2:
        # Quadratic
        library.extend([x**2, x*y, x*z, y**2, y*z, z**2])
        
    if max_degree >= 3:
        # Cubic
        library.extend([
            x**3, x**2*y, x**2*z, x*y**2, x*y*z, x*z**2,
            y**3, y**2*z, y*z**2, z**3
        ])
        
    if max_degree >= 4:
        # Quartic
        library.extend([
            x**4, x**3*y, x**3*z, x**2*y**2, x**2*y*z, x**2*z**2,
            x*y**3, x*y**2*z, x*y*z**2, x*z**3,
            y**4, y**3*z, y**2*z**2, y*z**3, z**4
        ])
        
    if max_degree >= 5:
        # Quintic
        library.extend([
            x**5, x**4*y, x**4*z, x**3*y**2, x**3*y*z, x**3*z**2,
            x**2*y**3, x**2*y**2*z, x**2*y*z**2, x**2*z**3,
            x*y**4, x*y**3*z, x*y**2*z**2, x*y*z**3, x*z**4,
            y**5, y**4*z, y**3*z**2, y**2*z**3, y*z**4, z**5
        ])
        
    return np.column_stack(library)

Theta = build_library(X, max_degree=5)

# Step 4: Sequential thresholded least-squares sparse regression solver
def sparsify_dynamics(Theta, X_dot, lam):
    n_features = Theta.shape[1]
    n_targets = X_dot.shape[1]
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(10):
        small_inds = np.abs(Xi) < lam
        Xi[small_inds] = 0.0
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.any(big_inds):
                Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
    return Xi

lam = 0.05
Xi = sparsify_dynamics(Theta, X_dot, lam)

# Step 5: Extract the scalar value representing the coefficient of x in the recovered x_dot equation
# Features order: [1, x, y, z, x^2, xy, xz, y^2, yz, z^2, ...]
# Index 0: 1
# Index 1: x
# Index 2: y
# The first row equation is X_dot[:, 0] corresponding to x_dot.
# The term for x is at index 1.
candidate_result = float(Xi[1, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))