import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Set up the space-time grid with x in [-30, 30], n = 512, t in [0, 20], m = 201
x = np.linspace(-30, 30, 512)
t = np.linspace(0, 20, 201)
dx = x[1] - x[0]
dt = t[1] - t[0]

X, T = np.meshgrid(x, t, indexing='ij')

# KdV equation: u_t + 6 u u_x + u_xxx = 0
# Initial condition: two-soliton solution
k1 = 0.4
k2 = 0.6
u0 = 2 * k1**2 / np.cosh(k1 * (x + 10))**2 + 2 * k2**2 / np.cosh(k2 * (x + 20))**2

n_pts = len(x)
ik = 1j * 2 * np.pi * np.fft.fftfreq(n_pts, d=dx)
ik3 = ik**3

def kdv_rhs(t_val, u, ik_arr, ik3_arr):
    ux = np.real(np.fft.ifft(ik_arr * np.fft.fft(u)))
    uxxx = np.real(np.fft.ifft(ik3_arr * np.fft.fft(u)))
    return -6 * u * ux - uxxx

sol = solve_ivp(kdv_rhs, [t[0], t[-1]], u0, t_eval=t, method='RK45', args=(ik, ik3), rtol=1e-8, atol=1e-8)
U = sol.y  # shape (n_pts, len(t))

# Step 2: Implement derivative estimation across spatial and temporal neighborhoods
# Using Fourier spectral derivatives for spatial (machine precision) and central finite differences for temporal
Ut = np.zeros_like(U)
Ux = np.zeros_like(U)
Uxx = np.zeros_like(U)
Uxxx = np.zeros_like(U)

for j in range(len(t)):
    uj = U[:, j]
    Ux[:, j] = np.real(np.fft.ifft(ik * np.fft.fft(uj)))
    Uxx[:, j] = np.real(np.fft.ifft((ik**2) * np.fft.fft(uj)))
    Uxxx[:, j] = np.real(np.fft.ifft(ik3 * np.fft.fft(uj)))

for i in range(len(x)):
    Ut[i, :] = np.gradient(U[i, :], dt, edge_order=2)

U_flat = U.flatten()
Ut_flat = Ut.flatten()
Ux_flat = Ux.flatten()
Uxx_flat = Uxx.flatten()
Uxxx_flat = Uxxx.flatten()

# Step 3: Build the library matrix Theta(U)
poly_order = 3
deriv_order = 3

library_columns = [np.ones_like(U_flat)]
library_names = ['1']

for p in range(1, poly_order + 1):
    library_columns.append(U_flat**p)
    library_names.append(f'u^{p}' if p > 1 else 'u')

derivs = [('ux', Ux_flat), ('uxx', Uxx_flat), ('uxxx', Uxxx_flat)]

for d_name, d_val in derivs:
    library_columns.append(d_val)
    library_names.append(d_name)
    for p in range(1, poly_order + 1):
        library_columns.append((U_flat**p) * d_val)
        library_names.append(f'u^{p}{d_name}' if p > 1 else f'u{d_name}')

Theta = np.column_stack(library_columns)

# Step 4: Implement the STRidge algorithm
def STRidge(Theta, Ut, lam, tol, iters=10):
    n_features = Theta.shape[1]
    w = np.linalg.lstsq(Theta.T @ Theta + lam * np.eye(n_features), Theta.T @ Ut, rcond=None)[0]
    
    for _ in range(iters):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0
        
        big_inds = ~small_inds
        if not np.any(big_inds):
            break
        
        Theta_sub = Theta[:, big_inds]
        w_sub = np.linalg.lstsq(Theta_sub.T @ Theta_sub + lam * np.eye(Theta_sub.shape[1]), Theta_sub.T @ Ut, rcond=None)[0]
        w[:] = 0
        w[big_inds] = w_sub
            
    return w

# Step 5: Execute the sparse regression pipeline
lam = 1e-5
tol = 0.1
xi = STRidge(Theta, Ut_flat, lam, tol)

# Step 6: Write out the numerical value of the coefficient corresponding to the uux term
target_idx = None
for idx, name in enumerate(library_names):
    if name in ['uux', 'u*ux', 'u^1ux']:
        target_idx = idx
        break

if target_idx is None:
    for idx, name in enumerate(library_names):
        if 'u' in name and 'ux' in name and 'uxx' not in name and 'uxxx' not in name:
            target_idx = idx
            break

candidate_result = float(xi[target_idx])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))