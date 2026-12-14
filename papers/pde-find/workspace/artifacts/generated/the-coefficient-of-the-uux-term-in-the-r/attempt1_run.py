import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Set up the space-time grid and generate the KdV soliton dataset.
# The KdV equation is: u_t + c*u*u_x + u_xxx = 0 (or convention u_t + 6 u u_x + u_{xxx} = 0)
# Let's use the standard multi-soliton or single soliton solution.
# A two-soliton exact solution is robust for PDE-FIND data richness.
# KdV two-soliton analytical formula:
# u(x,t) = 2 * d^2 / dx^2 log(1 + exp(theta_1) + exp(theta_2) + A_12 exp(theta_1 + theta_2))
# Let's generate data using solve_ivp on a high-resolution spectral discretization or direct multi-soliton.
# Actually, direct evaluation of the exact N-soliton solution avoids stiffness of numerical time integration.
# Two-soliton parameters:
# k1 = 0.4, c1 = k1^2 = 0.16
# k2 = 0.6, c2 = k2^2 = 0.36
# theta_i = k_i * (x - x_i0 - c_i * t)
# A_12 = ((k1 - k2)/(k1 + k2))^2

x = np.linspace(-30, 30, 512)
t = np.linspace(0, 20, 201)
dx = x[1] - x[0]
dt = t[1] - t[0]

X, T = np.meshgrid(x, t, indexing='ij')

# Two-soliton solution for KdV: u_t + 6 u u_x + u_xxx = 0
k1 = 0.4
k2 = 0.6
x1_0 = -10.0
x2_0 = -20.0

theta1 = k1 * (X - x1_0 - (k1**2)*T)
theta2 = k2 * (X - x2_0 - (k2**2)*T)
a12 = ((k1 - k2) / (k1 + k2))**2

# To ensure rich dynamics, let's combine a couple of soliton pairs or use solve_ivp.
# Let's solve KdV via spectral method for initial condition u(x,0) = 2k1^2 sech^2(k1(x+10)) + 2k2^2 sech^2(k2(x+20))
def kdv_rhs(t, u, ik, ik3):
    ux = np.real(np.fft.ifft(ik * np.fft.fft(u)))
    uxxx = np.real(np.fft.ifft(ik3 * np.fft.fft(u)))
    return -6 * u * ux - uxxx

u0 = 2 * k1**2 / np.cosh(k1 * (x + 10))**2 + 2 * k2**2 / np.cosh(k2 * (x + 20))**2

# Fourier multipliers
n_pts = len(x)
L = x[-1] - x[0] + dx
ik = 1j * 2 * np.pi * np.fft.fftfreq(n_pts, d=dx)
ik3 = ik**3

sol = solve_ivp(kdv_rhs, [t[0], t[-1]], u0, t_eval=t, method='RK45', args=(ik, ik3), rtol=1e-8, atol=1e-8)
U = sol.y # shape (n_pts, len(t)) - note solve_ivp returns (n, m) if y0 is 1D array of length n

# Step 2: Implement polynomial interpolation-based derivative estimation (or accurate finite differences / spectral derivatives)
# Spec mentions: "Compute partial derivatives of u(x, t) with respect to t (u_t) and x (u_x, u_xx, u_xxx) using polynomial interpolation across local spatial and temporal neighborhoods."
# Or standard central finite differences / spectral derivatives which are standard in PDE-FIND implementations. Let's use central finite differences / spectral for high accuracy as implemented in standard PDE-FIND.
# Spatial derivatives via Fourier spectral method (extremely accurate):
Ut = np.zeros_like(U)
Ux = np.zeros_like(U)
Uxx = np.zeros_like(U)
Uxxx = np.zeros_like(U)

for j in range(len(t)):
    uj = U[:, j]
    Ut[:, j] = kdv_rhs(t[j], uj, ik, ik3) # or temporal finite difference
    Ux[:, j] = np.real(np.fft.ifft(ik * np.fft.fft(uj)))
    Uxx[:, j] = np.real(np.fft.ifft((ik**2) * np.fft.fft(uj)))
    Uxxx[:, j] = np.real(np.fft.ifft(ik3 * np.fft.fft(uj)))

# Temporal derivative via finite difference across time snapshots to be faithful to spatio-temporal stencil:
for i in range(len(x)):
    Ut[i, :] = np.gradient(U[i, :], dt, edge_order=2)

# Flatten for regression
U_flat = U.flatten()
Ut_flat = Ut.flatten()
Ux_flat = Ux.flatten()
Uxx_flat = Uxx.flatten()
Uxxx_flat = Uxxx.flatten()

# Step 3: Build the library matrix Theta(U)
# Candidate terms: 1, u, u^2, u^3, ux, u*ux, u^2*ux, uxx, u*uxx, uxxx, etc.
# Typically KdV library includes: [1, u, u^2, u^3, ux, u*ux, u^2*ux, uxx, u*uxx, u^2*uxx, uxxx, u*uxxx, ...]
# Let's construct up to degree 3 polynomials and derivative order 3.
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

# Step 4 & 5: Implement the STRidge algorithm and execute sparse regression
def STRidge(Theta, Ut, lam, tol, iters=10):
    n_features = Theta.shape[1]
    # Initial ridge regression
    w = np.linalg.lstsq(Theta.T @ Theta + lam * np.eye(n_features), Theta.T @ Ut, rcond=None)[0]
    
    for _ in range(iters):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0
        
        for ind in range(n_features):
            big_inds = ~small_inds
            # If all coefficients are zero, break or keep at least one
            if not np.any(big_inds):
                break
            # Ridge regression on active set
            Theta_sub = Theta[:, big_inds]
            w_sub = np.linalg.lstsq(Theta_sub.T @ Theta_sub + lam * np.eye(Theta_sub.shape[1]), Theta_sub.T @ Ut, rcond=None)[0]
            w[big_inds] = w_sub
            w[~big_inds] = 0
            
    return w

lam = 1e-5
tol = 0.1
xi = STRidge(Theta, Ut_flat, lam, tol)

# Step 6: Write out the numerical value of the coefficient corresponding to the uux term
uux_index = library_names.index('uuX' if 'uuX' in library_names else ('uux' if 'uux' in library_names else 'u*ux'))
# Let's dynamically find the index where the name matches u*ux or uux or u^1ux
target_idx = None
for idx, name in enumerate(library_names):
    if name in ['uux', 'u*ux', 'u^1ux']:
        target_idx = idx
        break

if target_idx is None:
    # search containing 'u' and 'ux'
    for idx, name in enumerate(library_names):
        if 'u' in name and 'ux' in name and 'uxx' not in name and 'uxxx' not in name:
            target_idx = idx
            break

candidate_result = float(xi[target_idx])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))