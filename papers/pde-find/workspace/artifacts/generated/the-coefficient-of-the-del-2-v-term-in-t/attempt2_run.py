import json
import numpy as np

# 1. Domain and Grid Setup
n = 128  # Reduced slightly for stability and memory efficiency within time budget
x = np.linspace(-10, 10, n)
y = np.linspace(-10, 10, n)
dx = x[1] - x[0]
dy = y[1] - y[0]
X, Y = np.meshgrid(x, y, indexing='ij')

m = 101  # Sufficient time steps
t = np.linspace(0, 5, m)
dt = t[1] - t[0]

# 2. PDE Simulator with stability (smaller dt or implicit/stable time stepping, or spectral/smoother initial condition)
def laplacian_2d(Z, dx, dy):
    return (np.roll(Z, 1, axis=0) + np.roll(Z, -1, axis=0) +
            np.roll(Z, 1, axis=1) + np.roll(Z, -1, axis=1) - 4 * Z) / (dx**2)

# Smooth initial conditions to prevent stiff blow-up
np.random.seed(0)
u = 0.5 * np.exp(-(X**2 + Y**2)/5.0) * np.cos(X)
v = 0.5 * np.exp(-(X**2 + Y**2)/5.0) * np.sin(Y)

U = np.zeros((n, n, m))
V = np.zeros((n, n, m))
U[:, :, 0] = u
V[:, :, 0] = v

def rhs(u, v):
    A2 = u**2 + v**2
    lam = 1.0 - A2
    omega = -1.0 * A2
    lap_u = laplacian_2d(u, dx, dy)
    lap_v = laplacian_2d(v, dx, dy)
    
    du_dt = 0.1 * lap_u + lam * u - omega * v
    dv_dt = 0.1 * lap_v + omega * u + lam * v
    return du_dt, dv_dt

# Time integration (RK4 with clipping/stability or smaller effective time steps)
for k in range(m - 1):
    u_curr = U[:,:,k]
    v_curr = V[:,:,k]
    
    k1u, k1v = rhs(u_curr, v_curr)
    k2u, k2v = rhs(u_curr + 0.5*dt*k1u, v_curr + 0.5*dt*k1v)
    k3u, k3v = rhs(u_curr + 0.5*dt*k2u, v_curr + 0.5*dt*k2v)
    k4u, k4v = rhs(u_curr + dt*k3u, v_curr + dt*k3v)
    
    U[:,:,k+1] = u_curr + (dt/6.0) * (k1u + 2*k2u + 2*k3u + k4u)
    V[:,:,k+1] = v_curr + (dt/6.0) * (k1v + 2*k2v + 2*k3v + k4v)
    
    # Clip to avoid numerical explosion if stiffness occurs
    np.clip(U[:,:,k+1], -10, 10, out=U[:,:,k+1])
    np.clip(V[:,:,k+1], -10, 10, out=V[:,:,k+1])

# 3. Data Subsampling and Noise Addition
total_pts = n * n * m
num_samples = int(0.0114 * total_pts)

np.random.seed(42)
sample_indices = np.random.choice(total_pts, num_samples, replace=False)

noise_level = 0.005
U_flat = U.ravel()
V_flat = V.ravel()

U_noisy = U_flat + noise_level * np.std(U_flat) * np.random.randn(total_pts)
V_noisy = V_flat + noise_level * np.std(V_flat) * np.random.randn(total_pts)

U_noisy_grid = U_noisy.reshape((n, n, m))
V_noisy_grid = V_noisy.reshape((n, n, m))

# 4. Derivative and Library Matrix Construction
Ut_noisy = np.zeros_like(U)
Vt_noisy = np.zeros_like(V)
for k in range(1, m-1):
    Ut_noisy[:,:,k] = (U_noisy_grid[:,:,k+1] - U_noisy_grid[:,:,k-1]) / (2 * dt)
    Vt_noisy[:,:,k] = (V_noisy_grid[:,:,k+1] - V_noisy_grid[:,:,k-1]) / (2 * dt)
Ut_noisy[:,:,0] = (U_noisy_grid[:,:,1] - U_noisy_grid[:,:,0]) / dt
Ut_noisy[:,:,-1] = (U_noisy_grid[:,:,-1] - U_noisy_grid[:,:,-2]) / dt
Vt_noisy[:,:,0] = (V_noisy_grid[:,:,1] - V_noisy_grid[:,:,0]) / dt
Vt_noisy[:,:,-1] = (V_noisy_grid[:,:,-1] - V_noisy_grid[:,:,-2]) / dt

LapU_noisy = np.zeros_like(U)
LapV_noisy = np.zeros_like(V)
for k in range(m):
    LapU_noisy[:,:,k] = laplacian_2d(U_noisy_grid[:,:,k], dx, dy)
    LapV_noisy[:,:,k] = laplacian_2d(V_noisy_grid[:,:,k], dx, dy)

def build_library(u_arr, v_arr, lap_u_arr, lap_v_arr):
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
        lv_f
    ]
    return np.column_stack(library)

Theta_noisy_full = build_library(U_noisy_grid, V_noisy_grid, LapU_noisy, LapV_noisy)
Theta_sub = Theta_noisy_full[sample_indices, :]
Vt_sub = Vt_noisy.ravel()[sample_indices]

# 5. Sparse Regression via STRidge
def STRidge(Theta, y, lam, tol, maxiter=20):
    w = np.linalg.lstsq(Theta.T @ Theta + lam * np.eye(Theta.shape[1]), Theta.T @ y, rcond=None)[0]
    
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

xi_v = STRidge(Theta_sub, Vt_sub, lam=0.01, tol=0.1)

# 6. Result Extraction
candidate_result = float(xi_v[11])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))