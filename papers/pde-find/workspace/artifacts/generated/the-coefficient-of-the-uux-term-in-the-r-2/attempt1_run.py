import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Data Generation / Loading (Simulate Burgers' equation)
# Burgers' equation: u_t = -u * u_x + nu * u_xx
# nu = 0.1 (typical for PDE-FIND Burgers example, or we can use standard viscous Burgers)
# Let's set nu = 0.1 as commonly used in PDE-FIND (Rudy et al., 2017)
nu = 0.1

x = np.linspace(-8, 8, 256)
dx = x[1] - x[0]
t = np.linspace(0, 10, 101)

# Initial condition, e.g., u(x,0) = -sin(x/2) or similar, let's use standard u0 = -exp(-(x+4)^2 / 2) or standard PDE-FIND IC
# In PDE-FIND paper, often u0 = -sin(x) or similar. Let's use u0 = -np.sin(np.pi * x / 8) or standard gaussian/sine.
# Let's look at standard PDE-FIND setup for Burgers: u_t + u u_x - 0.1 u_xx = 0 on x in [-8, 8] with IC u(x,0) = -sin(x) or similar.
# Let's use IC: u(x, 0) = -np.sin(x)
u0 = -np.sin(x)

def burgers_rhs(t_val, u_vals):
    # Finite differences for spatial derivatives
    ux = np.zeros_like(u_vals)
    uxx = np.zeros_like(u_vals)
    
    # Periodic boundary conditions or Dirichlet? PDE-FIND uses periodic domain for [-8, 8] usually or padded.
    # Let's use periodic boundary conditions
    ux = (np.roll(u_vals, -1) - np.roll(u_vals, 1)) / (2 * dx)
    uxx = (np.roll(u_vals, -1) - 2 * u_vals + np.roll(u_vals, 1)) / (dx**2)
    
    return -u_vals * ux + nu * uxx

sol = solve_ivp(burgers_rhs, [t[0], t[-1]], u0, t_eval=t, method='RK45')
U = sol.y.T  # shape (101, 256), rows are time, cols are space

# Step 2: Derivative Computation
# Compute u_t, u_x, u_xx across the grid using finite differences / polynomial interpolation
# Here we use central finite differences for spatial derivatives and time derivatives
Nt, Nx = U.shape
Ut = np.zeros_like(U)
Ux = np.zeros_like(U)
Uxx = np.zeros_like(U)

# Time derivative using central differences in time (forward/backward at boundaries)
dt = t[1] - t[0]
for i in range(Nt):
    if i == 0:
        Ut[i] = (U[1] - U[0]) / dt
    elif i == Nt - 1:
        Ut[i] = (U[-1] - U[-2]) / dt
    else:
        Ut[i] = (U[i+1] - U[i-1]) / (2 * dt)

for j in range(Nt):
    # periodic spatial derivatives
    Ux[j] = (np.roll(U[j], -1) - np.roll(U[j], 1)) / (2 * dx)
    Uxx[j] = (np.roll(U[j], -1) - 2 * U[j] + np.roll(U[j], 1)) / (dx**2)

# Flatten for regression
Ut_flat = Ut.flatten()
U_flat = U.flatten()
Ux_flat = Ux.flatten()
Uxx_flat = Uxx.flatten()
Uuu_x_flat = (U * Ux).flatten()

# Step 3: Library Construction
# Candidate library Theta(U): 1, u, u^2, u_x, u * u_x, u_xx, u^2 * u_x, etc.
# For Burgers: u_t = xi_1 u_x + xi_2 u u_x + xi_3 u_xx + ...
# Let's build a library with polynomial terms up to degree 2 in u and derivatives up to order 2.
Theta = np.column_stack([
    np.ones_like(U_flat),
    U_flat,
    U_flat**2,
    Ux_flat,
    Uuu_x_flat,
    Uxx_flat,
    U_flat * Ux_flat,
    U_flat * Uxx_flat,
    U_flat**2 * Ux_flat
])

# Step 4: STRidge Optimization (Sequential Threshold Ridge Regression)
def STRidge(Theta, Y, lam, maxit, tol):
    n_features = Theta.shape[1]
    w = np.linalg.lstsq(Theta, Y, rcond=None)[0]
    
    for _ in range(maxit):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0
        
        for ind in range(n_features):
            big_inds = ~small_inds
            # If all coefficients are zero, break or handle
            if not np.any(big_inds):
                break
            # Ridge regression on active set
            sub_theta = Theta[:, big_inds]
            w_sub = np.linalg.pinv(sub_theta.T @ sub_theta + lam * np.eye(sub_theta.shape[1])) @ sub_theta.T @ Y
            w[big_inds] = w_sub
            w[~big_inds] = 0
            
    return w

# Run STRidge
lam = 0.05
maxit = 10
tol = 0.1
xi = STRidge(Theta, Ut_flat, lam, maxit, tol)

# Step 5: Candidate Result Extraction
# Library columns mapping:
# 0: 1
# 1: u
# 2: u^2
# 3: u_x
# 4: u * u_x  (this is the uux term)
# 5: u_xx
candidate_result = float(xi[4])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))