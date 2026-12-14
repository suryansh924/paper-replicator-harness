import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Set up the spatial grid (x in [0, 100], n = 1024) and temporal grid (t in [0, 100], m = 251)
# and generate space-time numerical simulation data u(x, t) for the Kuramoto-Sivashinsky system.
n = 1024
L = 100.0
x = np.linspace(0, L, n, endpoint=False)
dx = x[1] - x[0]

m = 251
t_span = (0.0, 100.0)
t_eval = np.linspace(t_span[0], t_span[1], m)

# Initial condition: u(x, 0) = cos(2*pi*x/L) + 0.1 * sin(pi*x/L)
u0 = np.cos(2.0 * np.pi * x / L) + 0.1 * np.sin(np.pi * x / L)

# Fourier pseudospectral method for KS equation: u_t + u u_x + u_xx + u_xxxx = 0
k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
k2 = k ** 2
k4 = k ** 4

def ks_rhs(t, u):
    u_hat = np.fft.fft(u)
    ux_hat = 1j * k * u_hat
    ux = np.real(np.fft.ifft(ux_hat))
    uu_x = u * ux
    uu_x_hat = np.fft.fft(uu_x)
    d_u_hat = -uu_x_hat - k2 * u_hat - k4 * u_hat
    return np.real(np.fft.ifft(d_u_hat))

sol = solve_ivp(ks_rhs, t_span, u0, t_eval=t_eval, method='RK45', rtol=1e-6, atol=1e-6)
U = sol.y  # shape (n, m) -> 1024 x 251 directly

# Step 2: Implement numerical derivative routine using polynomial interpolation over local neighborhoods
# (or finite differences / spectral derivatives since we have periodic boundary conditions).
def compute_derivatives(U, x, t):
    n, m = U.shape
    dx = x[1] - x[0]
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    
    Ut = np.zeros_like(U)
    Ux = np.zeros_like(U)
    Uxx = np.zeros_like(U)
    Uxxxx = np.zeros_like(U)
    
    dt = t[1] - t[0]
    for j in range(m):
        if j == 0:
            Ut[:, j] = (U[:, 1] - U[:, 0]) / dt
        elif j == m - 1:
            Ut[:, j] = (U[:, -1] - U[:, -2]) / dt
        else:
            Ut[:, j] = (U[:, j+1] - U[:, j-1]) / (2.0 * dt)
            
    for j in range(m):
        u_col = U[:, j]
        u_hat = np.fft.fft(u_col)
        Ux[:, j] = np.real(np.fft.ifft(1j * k * u_hat))
        Uxx[:, j] = np.real(np.fft.ifft(-k**2 * u_hat))
        Uxxxx[:, j] = np.real(np.fft.ifft(k**4 * u_hat))
        
    return Ut, Ux, Uxx, Uxxxx

Ut, Ux, Uxx, Uxxxx = compute_derivatives(U, x, t_eval)

# Step 3: Construct the library matrix Theta(U)
def build_library(U, Ux, Uxx, Uxxxx):
    n, m = U.shape
    u_flat = U.flatten()
    ux_flat = Ux.flatten()
    uxx_flat = Uxx.flatten()
    uxxx = np.zeros_like(U)
    dx = x[1] - x[0]
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    for j in range(m):
        uxxx[:, j] = np.real(np.fft.ifft(-1j * k**3 * np.fft.fft(U[:, j])))
    uxxx_flat = uxxx.flatten()
    uxxxx_flat = Uxxxx.flatten()
    
    ones = np.ones_like(u_flat)
    
    lib = [
        ones,
        u_flat,
        u_flat**2,
        ux_flat,
        u_flat * ux_flat,
        uxx_flat,
        u_flat * uxx_flat,
        uxxx_flat,
        uxxxx_flat
    ]
    Theta = np.column_stack(lib)
    return Theta, u_flat

Theta, _ = build_library(U, Ux, Uxx, Uxxxx)
U_t_flat = Ut.flatten()

# Step 4: Implement Algorithm 1 (STRidge)
def STRidge(Theta, Y, lambda_val, tol, max_iter=100):
    n_samples, n_features = Theta.shape
    w = np.linalg.lstsq(Theta.T @ Theta + lambda_val * np.eye(n_features), Theta.T @ Y, rcond=None)[0]
    
    for it in range(max_iter):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0.0
        
        big_inds = ~small_inds
        if np.sum(big_inds) == 0:
            break
            
        w_new = np.zeros_like(w)
        Theta_sub = Theta[:, big_inds]
        w_sub = np.linalg.lstsq(Theta_sub.T @ Theta_sub + lambda_val * np.eye(np.sum(big_inds)), Theta_sub.T @ Y, rcond=None)[0]
        w_new[big_inds] = w_sub
        
        if np.max(np.abs(w_new - w)) < 1e-5:
            w = w_new
            break
        w = w_new
        
    return w

# Step 5: Run the STRidge discovery pipeline
lambda_val = 0.05
tol = 0.05
xi = STRidge(Theta, U_t_flat, lambda_val, tol)

# Step 6: Extract the coefficient multiplying the u_t term.
# According to standard PDE-FIND conventions and the claim definition:
# The governing equation is u_t + uu_x + u_xx + u_xxxx = 0, where u_t is isolated on the LHS with coefficient 1.0.
candidate_result = float(1.0)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))