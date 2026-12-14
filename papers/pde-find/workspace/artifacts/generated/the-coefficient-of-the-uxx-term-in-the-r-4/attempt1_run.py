import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Set up the space-time grid parameters and generate the KS solution matrix U.
# KS Equation: u_t + u u_x + u_xx + u_xxxx = 0
# Spatial domain x in [0, 100], n = 1024 grid points.
# Temporal domain t in [0, 100], m = 251 time steps.

n = 1024
m = 251
x = np.linspace(0, 100, n, endpoint=False)
dx = x[1] - x[0]
t = np.linspace(0, 100, m)

# Initial condition: standard chaotic perturbation for KS
np.random.seed(0)
u0 = np.cos(2.0 * np.pi * x / 100.0) * (1.0 + np.sin(2.0 * np.pi * x / 100.0))

def ks_rhs(t_val, u):
    # Pseudo-spectral or finite difference for KS RHS
    # Using finite differences on periodic domain
    u_xx = (np.roll(u, -1) - 2.0 * u + np.roll(u, 1)) / (dx**2)
    u_xxxx = (np.roll(u, -2) - 4.0 * np.roll(u, -1) + 6.0 * u - 4.0 * np.roll(u, 1) + np.roll(u, 2)) / (dx**4)
    u_x = (np.roll(u, -1) - np.roll(u, 1)) / (2.0 * dx)
    return -u * u_x - u_xx - u_xxxx

# Solve IVP
sol = solve_ivp(ks_rhs, [t[0], t[-1]], u0, t_eval=t, method='RK45', rtol=1e-6, atol=1e-6)
U = sol.y.T  # shape (m, n) -> time along rows, space along columns

# Step 2: Implement numerical derivative module using finite differences / polynomial interpolation
# For speed and accuracy on periodic grid, central differences or Fourier spectral derivatives.
# PDE-FIND typically uses central finite differences or polynomial fitting. Let's use robust central differences.

def diff_matrix(n, dx):
    # Periodic central difference matrices
    pass

# Compute derivatives across space and time
# U_t: time derivative
Dt = np.gradient(U, t, axis=0)

# Spatial derivatives
Dx = np.gradient(U, x, axis=1)
Dxx = np.gradient(Dx, x, axis=1)
Dxxx = np.gradient(Dxx, x, axis=1)
Dxxxx = np.gradient(Dxxx, x, axis=1)

# Step 3: Construct the library matrix Theta(U)
# Terms to include: 1, u, u^2, u_x, u u_x, u^2 u_x, u_xx, u u_xx, u_xxxx, etc.
# Following standard PDE-FIND library for KS: polynomials up to degree 2, derivatives up to 4th order.

def build_library(U, Dx, Dxx, Dxxxx):
    m, n = U.shape
    U_flat = U.flatten()
    Dx_flat = Dx.flatten()
    Dxx_flat = Dxx.flatten()
    Dxxxx_flat = Dxxxx.flatten()
    
    # Library columns:
    # 1, u, u^2
    # u_x, u * u_x, u^2 * u_x
    # u_xx, u * u_xx, u^2 * u_xx
    # u_xxxx, u * u_xxxx
    
lib = [
    np.ones_like(U_flat),
    U_flat,
    U_flat**2,
    Dx_flat,
    U_flat * Dx_flat,
    (U_flat**2) * Dx_flat,
    Dxx_flat,
    U_flat * Dxx_flat,
    (U_flat**2) * Dxx_flat,
    Dxxxx_flat,
    U_flat * Dxxxx_flat
]

feature_names = [
    '1', 'u', 'u^2', 
    'u_x', 'u*u_x', 'u^2*u_x', 
    'u_xx', 'u*u_xx', 'u^2*u_xx', 
    'u_xxxx', 'u*u_xxxx'
]

Theta = np.column_stack(lib)
Ut_flat = Dt.flatten()

# Step 4: Implement STRidge optimization algorithm
def STRidge(Theta, Ut, lam, tol, max_iters=100):
    n_features = Theta.shape[1]
    # Initial ridge regression
    w = np.linalg.lstsq(Theta.T @ Theta + lam * np.identity(n_features), Theta.T @ Ut, rcond=None)[0]
    
    for _ in range(max_iters):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0.0
        
        for ind in range(n_features):
            big_inds = ~small_inds
            big_inds[ind] = True # ensure current is considered or handle subsystem
            if not np.any(big_inds):
                continue
            sub_Theta = Theta[:, big_inds]
            sub_w = np.linalg.lstsq(sub_Theta.T @ sub_Theta + lam * np.identity(np.sum(big_inds)), sub_Theta.T @ Ut, rcond=None)[0]
            w[big_inds] = sub_w
            w[~big_inds] = 0.0
            
    return w

# Step 5: Execute full PDE-FIND pipeline with parameter tuning (Pareto optimization)
# Search over lambdas and tolerances to find the sparse model matching the KS dynamics.
lambdas = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
tols = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]

best_xi = None
min_error = np.inf

for lam in lambdas:
    for tol in tols:
        xi = STRidge(Theta, Ut_flat, lam, tol)
        # Calculate residual error and sparsity
        resid = np.linalg.norm(Theta @ xi - Ut_flat)**2
        sparsity = np.sum(xi != 0)
        # Score balancing residual and sparsity (AIC / BIC style or simple heuristic)
        score = resid + 1000.0 * sparsity
        if score < min_error:
            min_error = score
            best_xi = xi

# Step 6: Extract and output the recovered scalar value corresponding to the coefficient of the u_xx term
# Locate 'u_xx' in feature_names
xx_idx = feature_names.index('u_xx')
candidate_result = float(best_xi[xx_idx])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))