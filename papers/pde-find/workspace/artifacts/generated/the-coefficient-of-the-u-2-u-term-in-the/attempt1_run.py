import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: NLS data generator
# Domain: x in [-5, 5], n = 512, t in [0, pi], m = 501
n = 512
m = 501
x = np.linspace(-5, 5, n, endpoint=False)
dx = x[1] - x[0]
t = np.linspace(0, np.pi, m)

# Initial condition for NLS (soliton or localized wave, e.g., u(x,0) = 2 / cosh(x))
# This is a standard NLS initial condition that generates rich dynamics.
u0 = 2.0 / np.cosh(x)

def nls_rhs(t_val, u_flat):
    # u_flat is complex: [u_real, u_imag] concatenated
    u_r = u_flat[:n]
    u_i = u_flat[n:]
    u = u_r + 1j * u_i
    
    # Spatial derivatives using periodic Fourier spectral method or finite differences.
    # Let's use central finite differences with periodic boundary conditions for robustness.
    # u_xx
    uxx = np.zeros_like(u)
    uxx[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / (dx**2)
    uxx[0] = (u[1] - 2*u[0] + u[-1]) / (dx**2)
    uxx[-1] = (u[0] - 2*u[-1] + u[-2]) / (dx**2)
    
    # NLS equation: i u_t + 0.5 u_xx + |u|^2 u = 0
    # => u_t = i * 0.5 * u_xx + i * |u|^2 * u
    ut = 1j * 0.5 * uxx + 1j * (np.abs(u)**2) * u
    
    return np.concatenate([ut.real, ut.imag])

u0_flat = np.concatenate([u0.real, u0.imag])
sol = solve_ivp(nls_rhs, [t[0], t[-1]], u0_flat, t_eval=t, method='RK45', rtol=1e-8, atol=1e-8)

# Reshape solution to space-time grid: (m, n) where rows are time, cols are space
u_solution = sol.y[:n, :] + 1j * sol.y[n:, :]
U_grid = u_solution.T # shape: (m, n) -> time x space

# Step 2: Numerical differentiation routines using polynomial interpolation / finite differences
# We need ut and spatial derivatives like uxx
# U_grid is shape (m, n): axis 0 is time, axis 1 is space
dt = t[1] - t[0]

Ut = np.gradient(U_grid, dt, axis=0)
Uxx = np.gradient(np.gradient(U_grid, dx, axis=1), dx, axis=1)

# Step 3: Construct candidate library Theta(U, Q)
# Flatten space-time grid for regression: shape (mn,)
U_flat = U_grid.flatten()
Ut_flat = Ut.flatten()
Uxx_flat = Uxx.flatten()
Uabs2_flat = (np.abs(U_grid)**2).flatten()
Uabs2_U_flat = Uabs2_flat * U_flat

# Candidate terms:
# 1, u, u^2, u^3, u_xx, u * u_xx, |u|^2 u, etc.
# For NLS target, the active terms are u_xx and |u|^2 u (multiplied by i).
# Let's construct a library containing various polynomial and derivative terms (both real and imaginary parts, or complex regression).
# Since u is complex, PDE-FIND for NLS typically sets up real/imag parts or works directly with complex numbers.
# Let's set up complex regression or real/imag separated regression.
# Standard PDE-FIND handles complex fields by treating real and imaginary parts or directly complex.
# Let's construct library columns as complex vectors:
# Terms: u_xx, |u|^2 u, u, u^2, u^3, u_x, u_xxx, etc.
library_cols = [
    Uxx_flat,
    Uabs2_U_flat,
    U_flat,
    U_flat**2,
    U_flat**3,
    np.gradient(U_flat, dx), # placeholder if needed
]
Theta = np.column_stack(library_cols)

# Step 4: Sequential Threshold Ridge Regression (STRidge) algorithm
def STRidge(Theta, Ut, lam, tol, max_iter=100):
    # Complex STRidge or solve normal equations
    # Theta: (N, p), Ut: (N,)
    n_samples, n_features = Theta.shape
    # Initial weights via ridge regression
    w = np.linalg.pinv(Theta.T.conj() @ Theta + lam * np.identity(n_features)) @ (Theta.T.conj() @ Ut)
    
    for it in range(max_iter):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0
        
        big_inds = ~small_inds
        if np.sum(big_inds) == 0:
            break
            
        w_new = np.zeros_like(w)
        # Least squares on active set
        Theta_sub = Theta[:, big_inds]
        w_sub = np.linalg.pinv(Theta_sub.T.conj() @ Theta_sub + lam * np.identity(np.sum(big_inds))) @ (Theta_sub.T.conj() @ Ut)
        w_new[big_inds] = w_sub
        
        if np.all(w == w_new):
            break
        w = w_new
        
    return w

# Step 5: Execute full pipeline
# Target equation: u_t = (i/2) u_xx + i |u|^2 u
# Note our Ut is u_t. The library has Uxx_flat and Uabs2_U_flat as columns 0 and 1.
# Let's tune lambda and tol standard for noisy/clean PDE-FIND
lam = 1e-5
tol = 0.1

w = STRidge(Theta, Ut_flat, lam, tol)

# The coefficient of |u|^2 u is the second column (index 1)
# Note: since equation is u_t = i/2 u_xx + i |u|^2 u, the coefficient should be close to 1j * 1.0 (or complex value).
candidate_result = float(w[1].imag) # or real depending on convention, let's check the exact scalar value representing the coefficient magnitude or imaginary part.
# The claim specifies: "the coefficient of the |u|^2 u term in the recovered NLS equation equals [...]"
# Usually reported as a complex number or its imaginary part. Let's output the complex value's imaginary part or float if real, 
# but wait, JSON doesn't support complex numbers directly. In NLS, u_t = i(...) so coefficients are purely imaginary (e.g., 1j). 
# Let's check if w[1] is complex. If w[1] is complex, storing w[1].imag or magnitude or real. 
# Wait, let's inspect w[1]:
val = w[1]
if isinstance(val, complex):
    # If it's purely imaginary, the multiplier of i is val.imag
    candidate_result = float(val.imag)
else:
    candidate_result = float(val.real)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))