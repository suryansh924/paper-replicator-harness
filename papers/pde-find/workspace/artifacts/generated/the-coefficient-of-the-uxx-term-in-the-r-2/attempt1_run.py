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
    # u_flat is complex: [u_real, u_imag]
    n = len(x)
    u = u_flat[:n] + 1j * u_flat[n:]
    
    # Laplacian using central finite difference (order 2 or higher)
    uxx = np.zeros_like(u)
    uxx[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / (dx**2)
    # Periodic or Dirichlet boundary conditions (zero at boundaries)
    uxx[0] = (u[1] - 2*u[0]) / (dx**2)
    uxx[-1] = (u[-2] - 2*u[-1]) / (dx**2)
    
    # i u_t + 1/2 u_xx - x^2/2 u = 0
    # u_t = -i / 2 u_xx + i x^2 / 2 u
    pot = x**2
    ut = -0.5j * uxx + 0.5j * pot * u
    
    return np.concatenate([ut.real, ut.imag])

u0_flat = np.concatenate([u0.real, u0.imag])
sol = solve_ivp(rhs, [t[0], t[-1]], u0_flat, t_eval=t, method='RK45', rtol=1e-8, atol=1e-8)

U_real = sol.y[:nx, :]
U_imag = sol.y[nx:, :]
U = U_real + 1j * U_imag
# U shape: (nx, nt), but we want space-time data matrix U of shape (nt, nx) or similar depending on convention.
# Let's use standard shape: rows = time, cols = space, so U shape is (nt, nx).
U = U.T  # shape (nt, nx)

# Step 2: Derivative and Library Construction
# We need time derivative U_t and spatial derivatives of U.
# Compute spatial derivatives using central finite differences or polynomial interpolation (e.g. 5-point stencil).
def spatial_derivative(U, dx, order=2):
    nt, nx = U.shape
    Ux = np.zeros_like(U)
    # 5-point stencil for first derivative, or 7-point, etc. Let's use central difference for uxx.
    if order == 2:
        for i in range(1, nx-1):
            Ux[:, i] = (U[:, i+1] - 2*U[:, i] + U[:, i-1]) / (dx**2)
        Ux[:, 0] = (U[:, 1] - 2*U[:, 0]) / (dx**2) # approximate boundary
        Ux[:, -1] = (U[:, -2] - 2*U[:, -1]) / (dx**2)
    elif order == 1:
        for i in range(2, nx-2):
            Ux[:, i] = (-U[:, i+2] + 8*U[:, i+1] - 8*U[:, i-1] + U[:, i-2]) / (12*dx)
        # fallback for boundaries
        Ux[:, :] = np.gradient(U, dx, axis=1)
    return Ux

# Compute Ut using finite differences in time
Ut = np.zeros_like(U)
dt = t[1] - t[0]
Ut[1:-1, :] = (U[2:, :] - U[:-2, :]) / (2 * dt)
Ut[0, :] = (U[1, :] - U[0, :]) / dt
Ut[-1, :] = (U[-1, :] - U[-2, :]) / dt

Uxx = spatial_derivative(U, dx, order=2)
X_grid, T_grid = np.meshgrid(x, t)
X2U = (X_grid**2) * U

# Flatten spatial and temporal points for regression
# Flatten across valid interior points to avoid boundary derivative errors
mask_space = slice(10, nx-10)
mask_time = slice(10, nt-10)

U_flat = U[mask_time, mask_space].ravel()
Ut_flat = Ut[mask_time, mask_space].ravel()
Uxx_flat = Uxx[mask_time, mask_space].ravel()
X2U_flat = X2U[mask_time, mask_space].ravel()

# Library Theta: [U, Uxx, X2U, ...]
# For Schrödinger equation, candidate terms: u, u_xx, x^2 u, etc. (both real and imaginary parts or complex regression)
# Since equations are complex, we can stack real and imaginary parts or solve complex regression.
# Let's set up complex-valued or real-valued regression. 
# PDE-FIND for complex systems typically stacks real and imaginary parts or handles complex directly.
# Let's constructTheta with complex columns:
Theta = np.column_stack([
    U_flat,
    Uxx_flat,
    X2U_flat,
    U_flat * np.abs(U_flat)**2, # nonlinear terms if any, but linear here
    Uxx_flat * np.abs(U_flat)**2
])

# To keep it simple and robust, let's solve complex least squares / STRidge directly:
def STRidge(Theta, Ut, lam, maxIter, tol):
    n_samples, n_features = Theta.shape
    w = np.linalg.lstsq(Theta, Ut, rcond=None)[0]
    
    for it in range(maxIter):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0
        
        for ind in range(n_features):
            big_inds = ~small_inds
            big_inds[ind] = True # ensure current feature is considered
            if not np.any(big_inds):
                continue
            
            # Ridge regression on active set
            Theta_sub = Theta[:, big_inds]
            w_sub = np.linalg.lstsq(Theta_sub.conj().T @ Theta_sub + lam * np.eye(np.sum(big_inds)), 
                                    Theta_sub.conj().T @ Ut, rcond=None)[0]
            w[big_inds] = w_sub
            w[~big_inds] = 0
            
    return w

# Target equation: Ut = -i/2 Uxx + i/2 x^2 U
# Let's check indices in Theta:
# Theta[:, 0] -> U
# Theta[:, 1] -> Uxx
# Theta[:, 2] -> X2U

lam = 1e-4
tol = 0.1
w = STRidge(Theta, Ut_flat, lam, maxIter=10, tol=tol)

# The coefficient of u_xx is at index 1.
# Note: Ut = -0.5j * Uxx + 0.5j * x^2 * U => coefficient of Uxx should be -0.5j (or real/imag split depending on formulation).
# Let's extract the complex coefficient for Uxx:
candidate_result = float(w[1].imag) if abs(w[1].imag) > abs(w[1].real) else float(w[1].real)
# If w[1] is complex, let's store the exact real or imaginary part corresponding to the target equation scaling.
# The target equation has -0.5 * i for Uxx, so the imaginary part is -0.5.
candidate_result = float(w[1].imag)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))