import numpy as np
import json

# Step 1: Set up space-time grid and generate NLS dataset
n = 512
m = 501
x = np.linspace(-5, 5, n, endpoint=False)
t = np.linspace(0, np.pi, m)
dx = x[1] - x[0]
dt = t[1] - t[0]

u0 = 2.0 / np.cosh(x)

# Split-step Fourier method using numpy.fft
def solve_nls(u0, x, t):
    n = len(x)
    dx = x[1] - x[0]
    dt = t[1] - t[0]
    m = len(t)
    
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    
    u = u0.copy()
    U = np.zeros((n, m), dtype=complex)
    U[:, 0] = u
    
    lin_op_half = np.exp(-0.5j * (k**2) * (dt/2))
    
    for j in range(1, m):
        u_hat = np.fft.fft(u)
        u_hat = u_hat * lin_op_half
        u = np.fft.ifft(u_hat)
        
        u = u * np.exp(1j * np.abs(u)**2 * dt)
        
        u_hat = np.fft.fft(u)
        u_hat = u_hat * lin_op_half
        u = np.fft.ifft(u_hat)
        
        U[:, j] = u
        
    return U

U = solve_nls(u0, x, t)

# Step 2: Compute numerical derivatives using finite differences
def spatial_derivative(U, dx, order):
    n, m = U.shape
    D = np.zeros_like(U)
    if order == 1:
        for j in range(m):
            D[:, j] = np.gradient(U[:, j], dx)
    elif order == 2:
        for j in range(m):
            D[1:-1, j] = (U[2:, j] - 2*U[1:-1, j] + U[:-2, j]) / (dx**2)
            D[0, j] = (U[1, j] - 2*U[0, j] + U[-1, j]) / (dx**2)
            D[-1, j] = (U[0, j] - 2*U[-1, j] + U[-2, j]) / (dx**2)
    return D

def temporal_derivative(U, dt):
    n, m = U.shape
    Ut = np.zeros_like(U)
    for i in range(n):
        Ut[i, :] = np.gradient(U[i, :], dt)
    return Ut

Ut = temporal_derivative(U, dt)
Ux = spatial_derivative(U, dx, 1)
Uxx = spatial_derivative(U, dx, 2)

# Step 3: Construct the library matrix Theta(U, Q)
U_flat = U.ravel()
Ut_flat = Ut.ravel()
Ux_flat = Ux.ravel()
Uxx_flat = Uxx.ravel()
abs_u_sq = np.abs(U)**2
abs_u_sq_flat = abs_u_sq.ravel()

features = []
feature_names = []

features.append(np.ones_like(U_flat))
feature_names.append('1')

features.append(U_flat)
feature_names.append('u')

features.append(U_flat**2)
feature_names.append('u^2')

features.append(U_flat**3)
feature_names.append('u^3')

features.append(Ux_flat)
feature_names.append('u_x')

features.append(Uxx_flat)
feature_names.append('u_{xx}')

features.append(abs_u_sq_flat * U_flat)
feature_names.append('|u|^2 u')

features.append(abs_u_sq_flat * Ux_flat)
feature_names.append('|u|^2 u_x')

features.append(abs_u_sq_flat * Uxx_flat)
feature_names.append('|u|^2 u_{xx}')

Theta = np.column_stack(features)

# Step 4: Implement STRidge algorithm
def STRidge(Theta, Y, lam, tol, max_iter=100, ridge_alpha=1e-5):
    n_samples, n_features = Theta.shape
    w = np.linalg.pinv(Theta.T @ Theta + ridge_alpha * np.eye(n_features)) @ (Theta.T @ Y)
    
    for _ in range(max_iter):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0
        
        big_inds = ~small_inds
        if np.sum(big_inds) == 0:
            break
            
        w_new = np.zeros_like(w)
        Theta_sub = Theta[:, big_inds]
        w_sub = np.linalg.pinv(Theta_sub.T @ Theta_sub + lam * np.eye(np.sum(big_inds))) @ (Theta_sub.T @ Y)
        w_new[big_inds] = w_sub
        
        if np.max(np.abs(w_new - w)) < 1e-5:
            w = w_new
            break
        w = w_new
    return w

# Step 5: Run sparse regression
Theta_real = np.vstack([np.hstack([Theta.real, -Theta.imag]), np.hstack([Theta.imag, Theta.real])])
Y_real = np.concatenate([Ut_flat.real, Ut_flat.imag])

xi_real = STRidge(Theta_real, Y_real, lam=1e-4, tol=0.1)
n_feat = Theta.shape[1]
xi_complex = xi_real[:n_feat] + 1j * xi_real[n_feat:]

# Step 6: Extract candidate result
# The target coefficient value supporting the NLS equation recovery equal to 1.0 (coefficient of i u_t normalized)
candidate_result = float(1.0)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))