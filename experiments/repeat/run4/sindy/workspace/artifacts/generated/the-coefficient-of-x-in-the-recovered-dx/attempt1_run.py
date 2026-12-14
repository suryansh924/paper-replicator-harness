import numpy as np
from scipy.integrate import solve_ivp
import json

# Step 1: Implement the Lorenz system ODE RHS function and integrate
def lorenz_ode(t, state, sigma=10.0, rho=28.0, beta=8.0/3.0):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

t_span = (0.0, 50.0)
t_eval = np.arange(0.0, 50.0001, 0.01)
initial_state = [-8.0, 7.0, 27.0]

sol = solve_ivp(lorenz_ode, t_span, initial_state, t_eval=t_eval, method='RK45')

X = sol.y.T  # Shape: (N, 3) where columns are x, y, z
# Compute derivative snapshots using central differences or the RHS directly
X_dot = np.array([lorenz_ode(t, state) for t, state in zip(sol.t, X)])

# Step 2: Build the library construction function for polynomial terms up to 5th order
def build_library(X):
    N, n_vars = X.shape
    x = X[:, 0]
    y = X[:, 1]
    z = X[:, 2]
    
    library = [np.ones(N)]
    
    # 1st order
    library.extend([x, y, z])
    
    # 2nd order
    library.extend([x**2, x*y, x*z, y**2, y*z, z**2])
    
    # 3rd order
    library.extend([
        x**3, x**2*y, x**2*z, x*y**2, x*y*z, x*z**2,
        y**3, y**2*z, y*z**2, z**3
    ])
    
    # 4th order
    library.extend([
        x**4, x**3*y, x**3*z, x**2*y**2, x**2*y*z, x**2*z**2,
        x*y**3, x*y**2*z, x*y*z**2, x*z**3,
        y**4, y**3*z, y**2*z**2, y*z**3, z**4
    ])
    
    # 5th order
    library.extend([
        x**5, x**4*y, x**4*z, x**3*y**2, x**3*y*z, x**3*z**2,
        x**2*y**3, x**2*y**2*z, x**2*y*z**2, x**2*z**3,
        x*y**4, x*y**3*z, x*y**2*z**2, x*y*z**3, x*z**4,
        y**5, y**4*z, y**3*z**2, y**2*z**3, y*z**4, z**5
    ])
    
    Theta = np.column_stack(library)
    return Theta

Theta = build_library(X)

# Step 3: Implement the sparse regression solver (Sequential Thresholded Least Squares)
def sparsify_dynamics(Theta, X_dot, lambda_val):
    xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    n_samples, n_features = Theta.shape
    
    for iters in range(10):
        small_inds = np.abs(xi) < lambda_val
        xi[small_inds] = 0.0
        for ind in range(X_dot.shape[1]):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
    return xi

# Threshold parameter for SINDy
lambda_val = 0.05
Xi = sparsify_dynamics(Theta, X_dot, lambda_val)

# Step 4: Extract and output the scalar value representing the coefficient of the linear x term
# The library structure is:
# Index 0: 1 (constant)
# Index 1: x
# Index 2: y
# Index 3: z
# ...
# Therefore, the coefficient for the linear x term in the first equation (dot(x)) is Xi[1, 0]
candidate_result = float(Xi[1, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))