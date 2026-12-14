import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Grid and Initial Condition Setup
# Spatial domain x in [-30, 30] with n = 512 grid points
n = 512
x = np.linspace(-30, 30, n, endpoint=False)
dx = x[1] - x[0]

# Temporal domain t in [0, 20] with m = 201 time steps
m = 201
t_eval = np.linspace(0, 20, m)

# KdV single soliton solution generator with amplitude c
def soliton_solution(x, t, c, x0=0):
    # u(x,t) = 0.5 * c * sech^2( sqrt(c)/2 * (x - c*t - x0) )
    phase = 0.5 * np.sqrt(c) * (x - c * t - x0)
    return 0.5 * c * (1.0 / np.cosh(phase))**2

# Multiple initial conditions (combining two amplitudes as per PDE-FIND KdV setup)
# e.g., soliton with c=2 and soliton with c=3 at different initial positions
def kdv_rhs(t, u, dx):
    # Spatial derivatives using periodic Fourier spectral method for high accuracy
    nx = len(u)
    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    
    u_hat = np.fft.fft(u)
    ux_hat = 1j * k * u_hat
    uxxx_hat = (1j * k)**3 * u_hat
    
    ux = np.real(np.ifft(ux_hat))
    uxxx = np.real(np.ifft(uxxx_hat))
    
    # KdV: u_t + 6 u u_x + u_xxx = 0 => u_t = -6 u u_x - u_xxx
    return -6.0 * u * ux - uxxx

# Generate data for multiple initial conditions and concatenate in time/space
# Amplitude 1
u0_1 = soliton_solution(x, 0.0, c=2.0, x0=-10.0)
sol_1 = solve_ivp(kdv_rhs, [0, 20], u0_1, t_eval=t_eval, method='RK45', args=(dx,), rtol=1e-8, atol=1e-8)

# Amplitude 2
u0_2 = soliton_solution(x, 0.0, c=3.0, x0=10.0)
sol_2 = solve_ivp(kdv_rhs, [0, 20], u0_2, t_eval=t_eval, method='RK45', args=(dx,), rtol=1e-8, atol=1e-8)

# Stack data: shape (m*2, n) -> flatten to space-time points
U_1 = sol_1.y.T # shape (m, n)
U_2 = sol_2.y.T # shape (m, n)

U_combined = np.vstack([U_1, U_2]) # shape (2m, n)

# Step 2: Derivative Computation Engine
# Compute derivatives using Fourier spectral differentiation across the combined data
def compute_derivatives(U, dx):
    # U has shape (N_samples, n_space)
    N_samples, nx = U.shape
    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    
    Ut = np.zeros_like(U)
    Ux = np.zeros_like(U)
    Uxx = np.zeros_like(U)
    Uxxx = np.zeros_like(U)
    
    # Time derivative via finite difference on each trajectory
    dt = t_eval[1] - t_eval[0]
    m_steps = len(t_eval)
    
    for i in range(2): # 2 trajectories
        U_traj = U[i*m_steps:(i+1)*m_steps, :]
        # Use gradient for time derivative
        Ut_traj = np.gradient(U_traj, dt, axis=0)
        Ut[i*m_steps:(i+1)*m_steps, :] = Ut_traj
        
        for j in range(m_steps):
            u_row = U_traj[j, :]
            u_hat = np.fft.fft(u_row)
            Ux[i*m_steps + j, :] = np.real(np.ifft(1j * k * u_hat))
            Uxx[i*m_steps + j, :] = np.real(np.ifft((1j * k)**2 * u_hat))
            Uxxx[i*m_steps + j, :] = np.real(np.ifft((1j * k)**3 * u_hat))
            
    return Ut.flatten(), Ux.flatten(), Uxx.flatten(), Uxxx.flatten(), U_combined.flatten()

Ut_flat, Ux_flat, Uxx_flat, Uxxx_flat, U_flat = compute_derivatives(U_combined, dx)

# Step 3: Library Matrix Constructor
# Build library Theta(U) containing polynomials of u and derivatives up to degree 3 / order 3
def build_library(U, Ux, Uxx, Uxxx):
    # Terms: 1, u, u^2, u^3, ux, u*ux, u^2*ux, uxx, u*uxx, uxxx
    ones = np.ones_like(U)
    library = [
        ones,
        U,
        U**2,
        U**3,
        Ux,
        U * Ux,
        (U**2) * Ux,
        Uxx,
        U * Uxx,
        Uxxx
    ]
    Theta = np.column_stack(library)
    return Theta

Theta = build_library(U_flat, Ux_flat, Uxx_flat, Uxxx_flat)
Y = Ut_flat

# Step 4: STRidge Solver
def STRidge(Theta, Y, lam, tol, max_iters=10):
    n_features = Theta.shape[1]
    # Initial ridge regression
    w = np.linalg.lstsq(Theta.T.dot(Theta) + lam * np.identity(n_features), Theta.T.dot(Y), rcond=None)[0]
    
    for _ in range(max_iters):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0.0
        
        big_inds = ~small_inds
        if np.sum(big_inds) == 0:
            break
            
        w_new = np.zeros(n_features)
        w_new[big_inds] = np.linalg.lstsq(Theta[:, big_inds].T.dot(Theta[:, big_inds]) + lam * np.identity(np.sum(big_inds)), Theta[:, big_inds].T.dot(Y), rcond=None)[0]
        
        if np.max(np.abs(w - w_new)) < 1e-5:
            w = w_new
            break
        w = w_new
        
    return w

# Step 5: Final Candidate Extraction
# Search over tolerances to find sparse and accurate recovery matching PDE-FIND Pareto logic
tolerances = np.logspace(-5, 0, 50)
best_xi = None
best_score = np.inf

# Fix lambda to a small value
lam = 1e-5

for tol in tolerances:
    xi = STRidge(Theta, Y, lam, tol)
    # Count non-zeros (complexity)
    nonzero = np.sum(xi != 0)
    if nonzero > 0:
        residual = np.linalg.norm(Y - Theta.dot(xi))**2
        # Score combining residual and complexity (AIC/BIC style or Pareto criterion)
        score = residual + 1000.0 * nonzero * np.log(Theta.shape[0])
        if score < best_score:
            best_score = score
            best_xi = xi

# Library column mapping:
# 0: 1
# 1: u
# 2: u^2
# 3: u^3
# 4: ux
# 5: u*ux
# 6: u^2*ux
# 7: uxx
# 8: u*uxx
# 9: uxxx

# Extract coefficient of uxxx (index 9)
candidate_result = float(best_xi[9])

# Output result exactly as specified
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))