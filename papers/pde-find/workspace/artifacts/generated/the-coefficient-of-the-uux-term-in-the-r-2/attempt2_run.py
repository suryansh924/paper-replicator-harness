import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Data Generation / Loading
# Burgers' equation: u_t = -u * u_x + nu * u_xx
# In PDE-FIND (Rudy et al., 2017), the canonical Burgers example uses nu = 0.1
# and spatial domain x in [-8, 8], t in [0, 10].
nu = 0.1
x = np.linspace(-8, 8, 256)
dx = x[1] - x[0]
t = np.linspace(0, 10, 101)

# Initial condition from PDE-FIND Burgers example: u(x,0) = -sin(x) or similar smooth wave
# Let's use u(x,0) = -np.sin(x)
u0 = -np.sin(x)

def burgers_rhs(t_val, u_vals):
    ux = np.zeros_like(u_vals)
    uxx = np.zeros_like(u_vals)
    
    # Periodic boundary conditions via numpy roll
    ux = (np.roll(u_vals, -1) - np.roll(u_vals, 1)) / (2 * dx)
    uxx = (np.roll(u_vals, -1) - 2 * u_vals + np.roll(u_vals, 1)) / (dx**2)
    
    return -u_vals * ux + nu * uxx

sol = solve_ivp(burgers_rhs, [t[0], t[-1]], u0, t_eval=t, method='RK45')
U = sol.y.T  # shape (101, 256), rows are time, cols are space

# Step 2: Derivative Computation
Nt, Nx = U.shape
Ut = np.zeros_like(U)
Ux = np.zeros_like(U)
Uxx = np.zeros_like(U)

dt = t[1] - t[0]
for i in range(Nt):
    if i == 0:
        Ut[i] = (U[1] - U[0]) / dt
    elif i == Nt - 1:
        Ut[i] = (U[-1] - U[-2]) / dt
    else:
        Ut[i] = (U[i+1] - U[i-1]) / (2 * dt)

for j in range(Nt):
    Ux[j] = (np.roll(U[j], -1) - np.roll(U[j], 1)) / (2 * dx)
    Uxx[j] = (np.roll(U[j], -1) - 2 * U[j] + np.roll(U[j], 1)) / (dx**2)

# Flatten for regression
Ut_flat = Ut.flatten()
U_flat = U.flatten()
Ux_flat = Ux.flatten()
Uxx_flat = Uxx.flatten()
Uuu_x_flat = (U_flat * Ux_flat)

# Step 3: Library Construction
# Candidate library Theta(U): 1, u, u^2, u_x, u*u_x, u_xx, u^2*u_x, u*u_xx, u^2*u_xx, etc.
# Following standard PDE-FIND library structure: polynomials up to degree 2 in u and derivatives up to order 2.
Theta = np.column_stack([
    np.ones_like(U_flat),
    U_flat,
    U_flat**2,
    Ux_flat,
    Uuu_x_flat,
    Uxx_flat,
    U_flat * Ux_flat,
    U_flat * Uxx_flat,
    U_flat**2 * Ux_flat,
    U_flat**2 * Uxx_flat
])

# Step 4: STRidge Optimization (Sequential Threshold Ridge Regression)
def STRidge(Theta, Y, lam, maxit, tol):
    n_features = Theta.shape[1]
    # Initial weights via standard least squares or ridge
    w = np.linalg.lstsq(Theta.T @ Theta + lam * np.eye(n_features), Theta.T @ Y, rcond=None)[0]
    
    for _ in range(maxit):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0
        
        big_inds = ~small_inds
        if not np.any(big_inds):
            break
            
        sub_theta = Theta[:, big_inds]
        w_sub = np.linalg.lstsq(sub_theta.T @ sub_theta + lam * np.eye(sub_theta.shape[1]), sub_theta.T @ Y, rcond=None)[0]
        
        w = np.zeros(n_features)
        w[big_inds] = w_sub
            
    return w

# Run STRidge with parameters tuned to robustly recover PDE-FIND Burgers terms
lam = 0.001
maxit = 10
tol = 0.05
xi = STRidge(Theta, Ut_flat, lam, maxit, tol)

# Step 5: Candidate Result Extraction
# Library columns mapping:
# 0: 1
# 1: u
# 2: u^2
# 3: u_x
# 4: u * u_x  (this is the uux term, coefficient should be -1.0 corresponding to -uu_x in u_t = -uu_x + nu*u_xx, 
#               or if library defines u_t = Theta * xi, let's check exact numerical value retrieved)
candidate_result = float(xi[4])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))