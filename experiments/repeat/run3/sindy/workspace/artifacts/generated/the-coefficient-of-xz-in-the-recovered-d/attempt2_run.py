import numpy as np
from scipy.integrate import solve_ivp
import json

# Step 1: Lorenz Simulator
def lorenz_system(t, state, sigma, beta, rho):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

t_start = 0.0
t_end = 25.0
dt = 0.01
t_eval = np.arange(t_start, t_end + dt, dt)
initial_state = [-8.0, 7.0, 27.0]

sigma = 10.0
beta = 8.0 / 3.0
rho = 28.0

sol = solve_ivp(
    fun=lorenz_system,
    t_span=(t_start, t_end),
    y0=initial_state,
    t_eval=t_eval,
    args=(sigma, beta, rho),
    method='RK45',
    rtol=1e-12,
    atol=1e-12
)

X = sol.y.T  # Shape: (m, 3), where columns are x, y, z
m, n = X.shape

# Compute time derivative matrix X_dot using central finite differences with forward/backward at ends
X_dot = np.zeros_like(X)
X_dot[0, :] = (X[1, :] - X[0, :]) / dt
X_dot[-1, :] = (X[-1, :] - X[-2, :]) / dt
X_dot[1:-1, :] = (X[2:, :] - X[:-2, :]) / (2 * dt)

# Step 2: Library Builder (polynomials up to 5th order)
def build_library(X, max_degree=5):
    m, n = X.shape
    import itertools
    
    powers = []
    for deg in range(max_degree + 1):
        for combo in itertools.combinations_with_replacement(range(n), deg):
            p = [0] * n
            for idx in combo:
                p[idx] += 1
            powers.append(p)
            
    powers = np.array(powers)
    
    Theta = np.zeros((m, len(powers)))
    feature_names = []
    
    for i, p in enumerate(powers):
        col = np.prod(X ** p, axis=1)
        Theta[:, i] = col
        
        # Name for debugging/tracking
        # To match exactly what standard libraries or our index expects, let's construct the exact string format.
        # In our previous attempt, feature_names used "x z" for x*z (since powers are x^1 and z^1).
        # Let's check how itertools or combination generates: vars are x, y, z (indices 0, 1, 2).
        # If combo has index 0 and 2, name_parts has ['x', 'z'], joined by " ". So "x z".
        name_parts = []
        vars_char = ['x', 'y', 'z']
        for var_idx, pow_val in enumerate(p):
            if pow_val > 0:
                if pow_val == 1:
                    name_parts.append(vars_char[var_idx])
                else:
                    name_parts.append(f"{vars_char[var_idx]}^{pow_val}")
        if not name_parts:
            feature_names.append("1")
        else:
            feature_names.append(" ".join(name_parts))
            
    return Theta, feature_names

Theta, feature_names = build_library(X, max_degree=5)

# Step 3: Sparse Regression Solver (Sequential Thresholded Least Squares - STLSQ)
def sparsify_dynamics(Theta, X_dot, lambda_param, max_iter=10, threshold=0.1):
    n_vars = X_dot.shape[1]
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]  # (p, n)
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < threshold
        Xi[small_inds] = 0
        for ind in range(n_vars):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0
            
    return Xi

Xi = sparsify_dynamics(Theta, X_dot, lambda_param=0.05, threshold=0.1)

# Step 4: Candidate Extraction
xi_2 = Xi[:, 1]

# Let's print or find the exact index for xz. 
# In Lorenz equation for dy/dt: x*(rho - z) - y = rho*x - x*z - y.
# So the coefficient of xz should be -1.0. Let's make sure we find the exact feature name.
# Feature for xz: x^1 y^0 z^1 -> name_parts = ['x', 'z'] -> "x z"
xz_index = feature_names.index("x z")
candidate_result = float(xi_2[xz_index])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))