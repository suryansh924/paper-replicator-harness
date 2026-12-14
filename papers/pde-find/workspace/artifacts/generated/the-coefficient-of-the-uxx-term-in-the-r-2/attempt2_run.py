import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Grid and Initial Condition Setup
nx = 512
nt = 401
x = np.linspace(-7.5, 7.5, nx)
dx = x[1] - x[0]
t = np.linspace(0, 10, nt)

# Initial condition for the quantum harmonic oscillator ground state:
# u(x,0) = exp(-x^2 / 2) * pi^{-1/4}
u0 = np.exp(-x**2 / 2.0) / (np.pi**0.25)

def rhs(t, u_flat):
    n = len(x)
    u = u_flat[:n] + 1j * u_flat[n:]
    
    # Laplacian using 4th-order or 2nd-order central finite differences
    uxx = np.zeros_like(u)
    uxx[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / (dx**2)
    uxx[0] = (u[1] - 2*u[0] + u[-1]) / (dx**2)   # Periodic padding or boundary
    uxx[-1] = (u[0] - 2*u[-1] + u[-2]) / (dx**2)
    
    pot = x**2
    ut = -0.5j * uxx + 0.5j * pot * u
    
    return np.concatenate([ut.real, ut.imag])

u0_flat = np.concatenate([u0.real, u0.imag])
sol = solve_ivp(rhs, [t[0], t[-1]], u0_flat, t_eval=t, method='RK45', rtol=1e-10, atol=1e-10)

U_real = sol.y[:nx, :]
U_imag = sol.y[nx:, :]
U = (U_real + 1j * U_imag).T  # shape (nt, nx)

# Step 2: Derivative and Library Construction using polynomial interpolation (e.g., 5-point stencil)
# 5-point stencil for first and second derivatives
def compute_derivatives(U, dx):
    nt, nx = U.shape
    Ux = np.zeros_like(U, dtype=complex)
    Uxx = np.zeros_like(U, dtype=complex)
    
    # Interior using 5-point stencil
    # f'(x) = (-f(x+2h) + 8f(x+h) - 8f(x-h) + f(x-2h)) / (12h)
    # f''(x) = (-f(x+2h) + 16f(x+h) - 30f(x) + 16f(x-h) - f(x-2h)) / (12h^2)
    for i in range(2, nx-2):
        Ux[:, i] = (-U[:, i+2] + 8*U[:, i+1] - 8*U[:, i-1] + U[:, i-2]) / (12 * dx)
        Uxx[:, i] = (-U[:, i+2] + 16*U[:, i+1] - 30*U[:, i] + 16*U[:, i-1] - U[:, i-2]) / (12 * dx**2)
        
    # Boundaries using lower order or periodic
    for i in [0, 1, nx-2, nx-1]:
        # fallback to 3-point or 2-point
        if i == 0:
            Ux[:, i] = (U[:, i+1] - U[:, i]) / dx
            Uxx[:, i] = (U[:, i+2] - 2*U[:, i+1] + U[:, i]) / (dx**2)
        elif i == 1:
            Ux[:, i] = (U[:, i+1] - U[:, i-1]) / (2*dx)
            Uxx[:, i] = (U[:, i+1] - 2*U[:, i] + U[:, i-1]) / (dx**2)
        elif i == nx-2:
            Ux[:, i] = (U[:, i+1] - U[:, i-1]) / (2*dx)
            Uxx[:, i] = (U[:, i+1] - 2*U[:, i] + U[:, i-1]) / (dx**2)
        elif i == nx-1:
            Ux[:, i] = (U[:, i] - U[:, i-1]) / dx
            Uxx[:, i] = (U[:, i] - 2*U[:, i-1] + U[:, i-2]) / (dx**2)
            
    return Ux, Uxx

Ux, Uxx = compute_derivatives(U, dx)

# Ut using central difference in time
Ut = np.zeros_like(U, dtype=complex)
dt = t[1] - t[0]
Ut[1:-1, :] = (U[2:, :] - U[:-2, :]) / (2 * dt)
Ut[0, :] = (U[1, :] - U[0, :]) / dt
Ut[-1, :] = (U[-1, :] - U[-2, :]) / dt

X_grid, T_grid = np.meshgrid(x, t)
X2U = (X_grid**2) * U

# Flatten across spatial and temporal interior points
mask_space = slice(5, nx-5)
mask_time = slice(5, nt-5)

U_flat = U[mask_time, mask_space].ravel()
Ut_flat = Ut[mask_time, mask_space].ravel()
Uxx_flat = Uxx[mask_time, mask_space].ravel()
X2U_flat = X2U[mask_time, mask_space].ravel()

# PDE-FIND handles complex equations by stacking real and imaginary parts or treating as complex directly.
# Let's construct a real-valued library by separating real and imaginary parts, or complex columns.
# Standard PDE-FIND for complex Schrödinger: 
# Theta columns: [U, Uxx, x^2 U] (both real and imaginary components treated as separate columns or complex least squares).
# Since numpy/scipy solve complex least squares directly, let's build Theta with complex entries:
Theta = np.column_stack([
    U_flat,
    Uxx_flat,
    X2U_flat
])

# Step 3: STRidge Sparse Regression Solver
def STRidge_complex(Theta, Ut, lam, maxIter, tol):
    n_samples, n_features = Theta.shape
    # Initial least squares solution
    w = np.linalg.lstsq(Theta.conj().T @ Theta + lam * np.eye(n_features), Theta.conj().T @ Ut, rcond=None)[0]
    
    for it in range(maxIter):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0
        
        for ind in range(n_features):
            big_inds = ~small_inds
            big_inds[ind] = True  # ensure current feature is active
            
            Theta_sub = Theta[:, big_inds]
            w_sub = np.linalg.lstsq(Theta_sub.conj().T @ Theta_sub + lam * np.eye(np.sum(big_inds)), 
                                    Theta_sub.conj().T @ Ut, rcond=None)[0]
            w[big_inds] = w_sub
            w[~big_inds] = 0
            
    return w

lam = 1e-6
tol = 0.05
w = STRidge_complex(Theta, Ut_flat, lam, maxIter=15, tol=tol)

# Step 4: Target Extraction
# Theta[:, 1] corresponds to Uxx.
# The governing equation is Ut = -0.5i Uxx + 0.5i x^2 U.
# Therefore, the coefficient of Uxx should be -0.5j.
# Extract the imaginary part of the coefficient of Uxx (index 1) as requested by the claim/spec:
candidate_result = float(w[1].imag)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))