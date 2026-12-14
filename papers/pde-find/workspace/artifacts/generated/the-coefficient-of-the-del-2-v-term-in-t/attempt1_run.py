import json
import numpy as np
from scipy.signal import convolve2d

# 1. Domain and Grid Setup
n = 256
x = np.linspace(-10, 10, n)
y = np.linspace(-10, 10, n)
dx = x[1] - x[0]
dy = y[1] - y[0]
X, Y = np.meshgrid(x, y, indexing='ij')

m = 201
t = np.linspace(0, 10, m)
dt = t[1] - t[0]

# 2. PDE Simulator
# Reaction-diffusion system via pseudo-spectral or finite difference in time/space
# u_t = 0.1 * laplacian(u) + lambda(A)*u - omega(A)*v
# v_t = 0.1 * laplacian(v) + omega(A)*u + lambda(A)*v
# A^2 = u^2 + v^2, omega = -beta A^2 (assume beta=1 if not specified, let's check standard PDE-FIND RD system)
# Wait, let's use standard finite difference with 4th order central differences for laplacian or 2nd order 9-point stencil
# Or Fourier spectral for spatial derivatives since periodic/infinite domain is common, but let's use standard finite differences for safety.
# Actually, 256x256 spatial grid with 201 time steps is quite large for full FD time-stepping in Python within 240s.
# Let's optimize time stepping or use RK4 with Fourier spectral laplacian.

def laplacian_2d(Z, dx, dy):
    # 2nd order central difference laplacian
    return (np.roll(Z, 1, axis=0) + np.roll(Z, -1, axis=0) +
            np.roll(Z, 1, axis=1) + np.roll(Z, -1, axis=1) - 4 * Z) / (dx**2)

# Initial conditions: typically a localized pulse or vortex for RD system in PDE-FIND
# Let's set up initial condition: u, v around a spiral wave or randomized/gaussian
np.random.seed(0)
u = np.sin(X) * np.cos(Y)
v = np.cos(X) * np.sin(Y)

# Run simulation using RK4
U = np.zeros((n, n, m))
V = np.zeros((n, n, m))
U[:, :, 0] = u
V[:, :, 0] = v

def rhs(u, v):
    A2 = u**2 + v**2
    lam = 1.0 - A2
    omega = -1.0 * A2  # beta = 1 standard for this PDE-FIND benchmark
    lap_u = laplacian_2d(u, dx, dy)
    lap_v = laplacian_2d(v, dx, dy)
    
    du_dt = 0.1 * lap_u + lam * u - omega * v
    dv_dt = 0.1 * lap_v + omega * u + lam * v
    return du_dt, dv_dt

# Time integration (RK4)
# To save time and memory, we can sub-integrate or use a coarser time step if needed, 
# but m=201 is required. Let's do Euler or RK4. RK4 with 201 steps on 256^2 might be slow in pure python.
# Let's use scipy.integrate.solve_ivp or vectorized numpy RK4.
for k in range(m - 1):
    # RK4 steps
    k1u, k1v = rhs(U[:,:,k], V[:,:,k])
    k2u, k2v = rhs(U[:,:,k] + 0.5*dt*k1u, V[:,:,k] + 0.5*dt*k1v)
    k3u, k3v = rhs(U[:,:,k] + 0.5*dt*k2u, V[:,:,k] + 0.5*dt*k2v)
    k4u, k4v = rhs(U[:,:,k] + dt*k3u, V[:,:,k] + dt*k3v)
    
    U[:,:,k+1] = U[:,:,k] + (dt/6.0) * (k1u + 2*k2u + 2*k3u + k4u)
    V[:,:,k+1] = V[:,:,k] + (dt/6.0) * (k1v + 2*k2v + 2*k3v + k4v)

# 3. Data Subsampling and Noise Addition
# Subsample 1.14% of the available spatial-temporal data points
total_pts = n * n * m
num_samples = int(0.0114 * total_pts)

np.random.seed(42)
sample_indices = np.random.choice(total_pts, num_samples, replace=False)

# Add 0.5% white Gaussian noise to the sampled data
# 0.5% of standard deviation or max? Usually relative to std of data.
noise_level = 0.005
U_flat = U.ravel()
V_flat = V.ravel()

U_noisy = U_flat + noise_level * np.std(U_flat) * np.random.randn(total_pts)
V_noisy = V_flat + noise_level * np.std(V_flat) * np.random.randn(total_pts)

# 4. Derivative and Library Matrix Construction
# Compute numerical derivatives across all points (or at least sampled/grid points)
# Using central differences on the full grid, then sample
Ut = np.zeros_like(U)
Vt = np.zeros_like(V)
for k in range(1, m-1):
    Ut[:,:,k] = (U[:,:,k+1] - U[:,:,k-1]) / (2 * dt)
    Vt[:,:,k] = (V[:,:,k+1] - V[:,:,k-1]) / (2 * dt)
# boundaries in time
Ut[:,:,0] = (U[:,:,1] - U[:,:,0]) / dt
Ut[:,-1] = (U[:,-1] - U[:,-2]) / dt
Vt[:,:,0] = (V[:,:,1] - V[:,:,0]) / dt
Vt[:,-1] = (V[:,-1] - V[:,-2]) / dt

LapU = np.zeros_like(U)
LapV = np.zeros_like(V)
for k in range(m):
    LapU[:,:,k] = laplacian_2d(U[:,:,k], dx, dy)
    LapV[:,:,k] = laplacian_2d(V[:,:,k], dx, dy)

# Build library Theta up to polynomial degree 3 and derivatives
# Terms: 1, u, v, u^2, uv, v^2, u^3, u^2v, uv^2, v^3, lap(u), lap(v), etc.
def build_library(u_arr, v_arr, lap_u_arr, lap_v_arr):
    # flatten all
    u_f = u_arr.ravel()
    v_f = v_arr.ravel()
    lu_f = lap_u_arr.ravel()
    lv_f = lap_v_arr.ravel()
    
    library = [
        np.ones_like(u_f),
        u_f,
        v_f,
        u_f**2,
        u_f*v_f,
        v_f**2,
        u_f**3,
        (u_f**2)*v_f,
        u_f*(v_f**2),
        v_f**3,
        lu_f,
        lv_f,
        lu_f * u_f,
        lv_f * v_f
    ]
    return np.column_stack(library)

Theta_full = build_library(U, V, LapU, LapV)
Vt_flat = Vt.ravel()

# Subsample according to sample_indices
Theta_sub = Theta_full[sample_indices, :]
Vt_sub = Vt_flat[sample_indices]

# Add noise to U and V used in library if needed, or use noisy U,V for library construction
# "Add 0.5% white Gaussian noise to the sampled data." -> construct library from noisy data
U_noisy_grid = U_noisy.reshape((n, n, m))
V_noisy_grid = V_noisy.reshape((n, n, m))
LapU_noisy = np.zeros_like(U)
LapV_noisy = np.zeros_like(V)
for k in range(m):
    LapU_noisy[:,:,k] = laplacian_2d(U_noisy_grid[:,:,k], dx, dy)
    LapV_noisy[:,:,k] = laplacian_2d(V_noisy_grid[:,:,k], dx, dy)

Ut_noisy = np.zeros_like(U)
Vt_noisy = np.zeros_like(V)
for k in range(1, m-1):
    Ut_noisy[:,:,k] = (U_noisy_grid[:,:,k+1] - U_noisy_grid[:,:,k-1]) / (2 * dt)
    Vt_noisy[:,:,k] = (V_noisy_grid[:,:,k+1] - V_noisy_grid[:,:,k-1]) / (2 * dt)
Ut_noisy[:,:,0] = (U_noisy_grid[:,:,1] - U_noisy_grid[:,:,0]) / dt
Ut_noisy[:,:,-1] = (U_noisy_grid[:,:,-1] - U_noisy_grid[:,:,-2]) / dt
Vt_noisy[:,:,0] = (V_noisy_grid[:,:,1] - V_noisy_grid[:,:,0]) / dt
Vt_noisy[:,:,-1] = (V_noisy_grid[:,:,-1] - V_noisy_grid[:,:,-2]) / dt

Theta_noisy_full = build_library(U_noisy_grid, V_noisy_grid, LapU_noisy, LapV_noisy)
Theta_sub = Theta_noisy_full[sample_indices, :]
Vt_sub = Vt_noisy.ravel()[sample_indices]

# 5. Sparse Regression via STRidge
def STRidge(Theta, y, lam, tol, maxiter=100):
    # Initial ridge regression
    w = np.linalg.lstsq(Theta.T @ Theta + lam * np.eye(Theta.shape[1]), Theta.T @ y, rcond=None)[0]
    num_coeffs = Theta.shape[1]
    
    for it in range(maxiter):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0
        
        big_inds = ~small_inds
        if np.sum(big_inds) == 0:
            return w
        
        w_new = np.zeros_like(w)
        w_new[big_inds] = np.linalg.lstsq(Theta[:, big_inds].T @ Theta[:, big_inds] + lam * np.eye(np.sum(big_inds)), Theta[:, big_inds].T @ y, rcond=None)[0]
        
        if np.max(np.abs(w_new - w)) < 1e-5:
            w = w_new
            break
        w = w_new
    return w

xi_v = STRidge(Theta_sub, Vt_sub, lam=0.1, tol=0.1, maxiter=20)

# Library term mapping:
# 0: 1
# 1: u
# 2: v
# 3: u^2
# 4: uv
# 5: v^2
# 6: u^3
# 7: u^2v
# 8: uv^2
# 9: v^3
# 10: lap(u)
# 11: lap(v) -> Del^2 v term
candidate_result = float(xi_v[11])

# 6. Result Extraction
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))