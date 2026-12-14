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

# Initial condition for the quantum harmonic oscillator ground state (or a coherent state)
# For Schrödinger: i u_t + 0.5 u_xx - 0.5 x^2 u = 0 => u_t = (i/2) u_xx - (i/2) x^2 u
# Ground state solution: u(x,t) = exp(-i t / 2) * exp(-x^2 / 2) (up to normalization)
u0 = np.exp(-x**2 / 2.0).astype(complex)

# Solve the Schrödinger equation using scipy.integrate.solve_ivp
# PDE: u_t = -i / 2 * u_xx + i / 2 * x^2 * u
X2 = x**2

def schrodinger_rhs(t_val, u_flat):
    u = u_flat
    # Compute second derivative using central finite differences with periodic or Dirichlet boundaries
    # Using second-order central difference for u_xx
    uxx = np.zeros_like(u)
    uxx[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / (dx**2)
    # Boundaries (zero Dirichlet or padded)
    uxx[0] = (u[1] - 2*u[0]) / (dx**2)
    uxx[-1] = (u[-2] - 2*u[-1]) / (dx**2)
    
    ut = -0.5j * uxx + 0.5j * X2 * u
    return ut

sol = solve_ivp(schrodinger_rhs, [t[0], t[-1]], u0, t_eval=t, method='RK45', rtol=1e-8, atol=1e-8)
U = sol.y.T # Shape (m, n) complex

# Step 2: Library Matrix & Potential Construction
# Construct candidate library Theta(U, Q) containing polynomial and derivative terms:
# Terms: 1, u, u^2, u^3, u_x, u_xx, x*u, x^2*u, etc.
# Specifically, we need terms like u, u_xx, x^2*u, etc.
# Let's construct a standard PDE-FIND library for complex valued or real/imag separated systems.
# Following standard PDE-FIND for Schrödinger:
# Candidate terms: u, u_xx, x^2*u, u*u, u^2*u, etc.
# Let's build a comprehensive library including polynomial orders up to 3 and derivatives up to u_xxxx, and potential terms x^2 u, x u, etc.

def build_library(U, x, dx):
    m, n = U.shape
    # Spatial derivatives
    Ux = np.zeros_like(U)
    Uxx = np.zeros_like(U)
    Uxxx = np.zeros_like(U)
    Uxxxx = np.zeros_like(U)
    
    for i in range(m):
        ui = U[i]
        # Central differences for derivatives
        ux = np.gradient(ui, dx)
        uxx = np.gradient(ux, dx)
        uxxx = np.gradient(uxx, dx)
        uxxxx = np.gradient(uxxx, dx)
        Ux[i] = ux
        Uxx[i] = uxx
        Uxxx[i] = uxxx
        Uxxxx[i] = uxxxx

    # Flatten spatio-temporal grid
    U_flat = U.flatten()
    Ux_flat = Ux.flatten()
    Uxx_flat = Uxx.flatten()
    X_mat = np.outer(np.ones(m), x).flatten()
    
    # Library columns list
    lib = []
    desc = []
    
    # Constant
    lib.append(np.ones_like(U_flat))
    desc.append('1')
    
    # Linear u and derivatives and potential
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
    
    # Potential and coordinate terms
    lib.append(X_mat * U_flat)
    desc.append('x*u')
    lib.append((X_mat**2) * U_flat)
    desc.append('x^2*u')
    lib.append((X_mat**3) * U_flat)
    desc.append('x^3*u')
    
    # Nonlinear terms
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
    Ut[:, j] = np.gradient(U[:, j], t[0, 1] - t[0, 0] if t.ndim > 1 else t[1] - t[0])
Ut_flat = Ut.flatten()

# Step 4: STRidge Sparse Regression
def STRidge(Theta, Ut, lam, tol, max_iter=100):
    # Complex STRidge
    n_samples, n_features = Theta.shape
    # Initial ridge regression
    w = np.linalg.lstsq(Theta.T @ Theta + lam * np.eye(n_features), Theta.T @ Ut, rcond=None)[0]
    
    for it in range(max_iter):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0
        
        big_inds = ~small_inds
        if np.sum(big_inds) == 0:
            break
            
        w_new = np.zeros_like(w)
        # Solve least squares on active set
        Theta_sub = Theta[:, big_inds]
        w_sub = np.linalg.lstsq(Theta_sub.T @ Theta_sub + lam * np.eye(np.sum(big_inds)), Theta_sub.T @ Ut, rcond=None)[0]
        w_new[big_inds] = w_sub
        
        if np.all(w == w_new):
            break
        w = w_new
        
    return w

# Run STRidge with appropriate regularization and tolerance
lam = 1e-5
tol = 0.1
xi = STRidge(Theta, Ut_flat, lam, tol)

# Step 5: Scalar Extraction
# Identify the index for 'x^2*u'
target_idx = desc.index('x^2*u')
candidate_result = float(np.imag(xi[target_idx])) if np.iscomplexobj(xi[target_idx]) else float(xi[target_idx])
# If the coefficient is complex (since equation has i u_t = ... => u_t = (i/2) u_xx - (i/2) x^2 u),
# let's check the exact value or store the real/imag component corresponding to the governing equation coefficient.
# The governing coefficient for x^2*u in u_t = (i/2)u_xx - (i/2)x^2 u is -0.5j.
# The user prompt asks for "the coefficient of the x^2 u term in the recovered Schrödinger equation".
# We report the complex value or its imaginary part depending on convention, but keeping it as float or complex.
# Python json does not support complex natively, so if it's complex, take the relevant component or store float representation.
# Actually, let's check if xi[target_idx] is complex:
val = xi[target_idx]
if isinstance(val, complex) or np.iscomplexobj(val):
    candidate_result = float(val.imag) if abs(val.imag) > abs(val.real) else float(val.real)
else:
    candidate_result = float(val)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))