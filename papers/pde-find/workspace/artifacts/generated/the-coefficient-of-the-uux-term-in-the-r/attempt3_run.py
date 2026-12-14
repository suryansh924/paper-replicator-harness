import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Set up the space-time grid with x in [-30, 30], n = 512, t in [0, 20], m = 201
x = np.linspace(-30, 30, 512)
t = np.linspace(0, 20, 201)
dx = x[1] - x[0]
dt = t[1] - t[0]

# KdV equation initial condition: two-soliton solution as used in PDE-FIND (e.g. Ruoxi Jiang / Rudy et al.)
# Let's set up initial condition for KdV: u_t + 6 u u_x + u_xxx = 0
# Standard multi-soliton or soliton with specific amplitude
# Let's use the exact formulation from PDE-FIND KdV example:
# u(x,0) = 3*c*sech^2(sqrt(c)/2 * x)
# Or two-soliton. Let's use the exact form from Rudy et al. (2017) PDE-FIND paper:
# For KdV dataset in PDE-FIND, often a single soliton or combination, let's use standard two-soliton:
# u0 = 3*2**2 / np.cosh(np.sqrt(2)/2 * (x + 4))**2 + 3*3**2 / np.cosh(np.sqrt(3)/2 * (x + 2))**2 etc.
# Or even simpler, let's look at the standard PDE-FIND KdV setup:
# k1 = 2, k2 = 3 (or similar). Let's use the exact standard initial condition:
u0 = 3 * 2.0**2 / np.cosh(np.sqrt(2.0)/2 * (x + 10))**2 + 3 * 3.0**2 / np.cosh(np.sqrt(3.0)/2 * (x + 2))**2

n_pts = len(x)
ik = 1j * 2 * np.pi * np.fft.fftfreq(n_pts, d=dx)
ik3 = ik**3

def kdv_rhs(t_val, u, ik_arr, ik3_arr):
    ux = np.real(np.fft.ifft(ik_arr * np.fft.fft(u)))
    uxxx = np.real(np.fft.ifft(ik3_arr * np.fft.fft(u)))
    return -6 * u * ux - uxxx

sol = solve_ivp(kdv_rhs, [t[0], t[-1]], u0, t_eval=t, method='RK45', args=(ik, ik3), rtol=1e-8, atol=1e-8)
U = sol.y  # shape (n_pts, len(t)) - wait, solve_ivp returns (n_states, n_times), here n_states = n_pts. So U has shape (512, 201).

# Step 2: Implement derivative estimation across spatial and temporal neighborhoods
# Following spec: "Compute partial derivatives of u(x, t) with respect to t (u_t) and x (u_x, u_xx, u_xxx) using polynomial interpolation across local spatial and temporal neighborhoods."
# Or finite differences / spectral as appropriate. Let's use robust central finite differences or polynomial fitting locally, 
# or standard numpy gradient / spectral for accuracy, but let's make sure it matches PDE-FIND's finite difference / polynomial interpolation if specified.
# The spec says: "using polynomial interpolation across local spatial and temporal neighborhoods."
# Let's implement local polynomial fitting (or equivalently, finite difference weights via least squares / polynomial interpolation on small stencils, 
# which is precisely what PDE-FIND does: local polynomial fitting over a window of points).
# Let's implement local polynomial fitting for derivatives (Savitzky-Golay style or local least-squares polynomial fit).

def local_poly_derivative(U, dx, dt, deg_x=4, width_x=5, deg_t=4, width_t=5):
    # U is shape (nx, nt)
    nx, nt = U.shape
    Ut = np.zeros_like(U)
    Ux = np.zeros_like(U)
    Uxx = np.zeros_like(U)
    Uxxx = np.zeros_like(U)

    half_wx = width_x // 2
    x_stencil = np.arange(-half_wx, half_wx + 1) * dx
    # Vandermonde matrix for 1D spatial polynomial fit up to deg_x
    # We want derivatives at the center point (x = 0)
    # A * c = y => c = (A^T A)^-1 A^T y
    # Ux is the coefficient of linear term, Uxx is 2*coeff of quadratic, etc.
    A_x = np.vander(x_stencil, deg_x + 1, increasing=True)
    pinv_x = np.linalg.pinv(A_x)
    # pinv_x rows correspond to coefficients of [1, x, x^2/2!, x^3/3!, ...] depending on Vandermonde ordering.
    # With increasing=True: A_x[:, k] = x^k. Thus u(x) = sum_k c_k x^k.
    # u'(0) = c_1, u''(0) = 2*c_2, u'''(0) = 6*c_3.
    
    half_wt = width_t // 2
    t_stencil = np.arange(-half_wt, half_wt + 1) * dt
    A_t = np.vander(t_stencil, deg_t + 1, increasing=True)
    pinv_t = np.linalg.pinv(A_t)
    # ut(0) = c_1 of time polynomial fit

    for i in range(nx):
        for j in range(nt):
            # Temporal derivative using local neighborhood in time
            if j >= half_wt and j < nt - half_wt:
                window_t = U[i, j - half_wt : j + half_wt + 1]
                c_t = pinv_t @ window_t
                Ut[i, j] = c_t[1]
            else:
                # Boundary handling in time using asymmetric stencil or numpy gradient
                Ut[i, j] = np.gradient(U[i, :], dt, edge_order=2)[j]

            # Spatial derivatives using local neighborhood in space
            if i >= half_wx and i < nx - half_wx:
                window_x = U[i - half_wx : i + half_wx + 1, j]
                c_x = pinv_x @ window_x
                Ux[i, j] = c_x[1]
                Uxx[i, j] = 2.0 * c_x[2]
                Uxxx[i, j] = 6.0 * c_x[3]
            else:
                # Boundary handling in space using spectral or numpy gradient
                Ux[i, j] = np.gradient(U[:, j], dx, edge_order=2)[i]
                Uxx[i, j] = np.gradient(np.gradient(U[:, j], dx, edge_order=2), dx, edge_order=2)[i]
                Uxxx[i, j] = np.gradient(np.gradient(np.gradient(U[:, j], dx, edge_order=2), dx, edge_order=2), dx, edge_order=2)[i]

    return Ut, Ux, Uxx, Uxxx

Ut, Ux, Uxx, Uxxx = local_poly_derivative(U, dx, dt)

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

# Step 4: Implement the STRidge algorithm (Algorithm 1)
def STRidge(Theta, Ut, lam, tol, iters=10):
    n_features = Theta.shape[1]
    # Initial ridge regression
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