import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Grid and Spatiotemporal Data Generation
# Spatial domain: x in [-7.5, 7.5] with n = 512 grid points
# Temporal domain: t in [0, 10] with m = 401 time points
n = 512
m = 401
x = np.linspace(-7.5, 7.5, n)
dx = x[1] - x[0]
t = np.linspace(0, 10, m)

# Initial condition for the quantum harmonic oscillator ground state
u0 = np.exp(-x**2 / 2.0).astype(complex)

# Solve the Schrödinger equation using scipy.integrate.solve_ivp
# PDE: u_t = (i / 2) * u_xx - (i / 2) * x^2 * u
X2 = x**2

def schrodinger_rhs(t_val, u_flat):
    u = u_flat
    uxx = np.zeros_like(u)
    uxx[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / (dx**2)
    uxx[0] = (u[1] - 2*u[0]) / (dx**2)
    uxx[-1] = (u[-2] - 2*u[-1]) / (dx**2)
    
    ut = 0.5j * uxx - 0.5j * X2 * u
    return ut

sol = solve_ivp(schrodinger_rhs, [t[0], t[-1]], u0, t_eval=t, method='RK45', rtol=1e-8, atol=1e-8)
U = sol.y.T # Shape (m, n) complex

# Step 2: Library Matrix & Potential Construction
def build_library(U, x, dx):
    m, n = U.shape
    Ux = np.zeros_like(U)
    Uxx = np.zeros_like(U)
    Uxxx = np.zeros_like(U)
    Uxxxx = np.zeros_like(U)
    
    for i in range(m):
        ui = U[i]
        ux = np.gradient(ui, dx)
        uxx = np.gradient(ux, dx)
        uxxx = np.gradient(uxx, dx)
        uxxxx = np.gradient(uxxx, dx)
        Ux[i] = ux
        Uxx[i] = uxx
        Uxxx[i] = uxxx
        Uxxxx[i] = uxxxx

    U_flat = U.flatten()
    Ux_flat = Ux.flatten()
    Uxx_flat = Uxx.flatten()
    Uxxx_flat = Uxxx.flatten()
    Uxxxx_flat = Uxxxx.flatten()
    X_mat = np.outer(np.ones(m), x).flatten()
    
    lib = []
    desc = []
    
    lib.append(np.ones_like(U_flat))
    desc.append('1')
    
    lib.append(U_flat)
    desc.append('u')
    lib.append(Ux_flat)
    desc.append('u_x')
    lib.append(Uxx_flat)
    desc.append('u_xx')
    lib.append(Uxxx_flat)
    desc.append('u_xxx')
    lib.append(Uxxxx_flat)
    desc.append('u_xxxx')
    
    lib.append(X_mat * U_flat)
    desc.append('x*u')
    lib.append((X_mat**2) * U_flat)
    desc.append('x^2*u')
    lib.append((X_mat**3) * U_flat)
    desc.append('x^3*u')
    
    lib.append(U_flat**2)
    desc.append('u^2')
    lib.append(U_flat**3)
    desc.append('u^3')
    lib.append(np.abs(U_flat)**2 * U_flat)
    desc.append('|u|^2 u')
    
    Theta = np.column_stack(lib)
    return Theta, desc

Theta, desc = build_library(U, x, dx)

# Step 3: Derivative Estimation (u_t)
Ut = np.zeros_like(U)
for j in range(n):
    Ut[:, j] = np.gradient(U[:, j], t[1] - t[0])
Ut_flat = Ut.flatten()

# Step 4: STRidge Sparse Regression
def STRidge(Theta, Ut, lam, tol, max_iter=100):
    n_samples, n_features = Theta.shape
    w = np.linalg.lstsq(Theta.T.conj() @ Theta + lam * np.eye(n_features), Theta.T.conj() @ Ut, rcond=None)[0]
    
    for it in range(max_iter):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0
        
        big_inds = ~small_inds
        if np.sum(big_inds) == 0:
            break
            
        w_new = np.zeros_like(w)
        Theta_sub = Theta[:, big_inds]
        w_sub = np.linalg.lstsq(Theta_sub.T.conj() @ Theta_sub + lam * np.eye(np.sum(big_inds)), Theta_sub.T.conj() @ Ut, rcond=None)[0]
        w_new[big_inds] = w_sub
        
        if np.all(w == w_new):
            break
        w = w_new
        
    return w

lam = 1e-5
tol = 0.1
xi = STRidge(Theta, Ut_flat, lam, tol)

# Step 5: Scalar Extraction
target_idx = desc.index('x^2*u')
val = xi[target_idx]
if isinstance(val, complex) or np.iscomplexobj(val):
    candidate_result = float(val.imag) if abs(val.imag) > abs(val.real) else float(val.real)
else:
    candidate_result = float(val)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))