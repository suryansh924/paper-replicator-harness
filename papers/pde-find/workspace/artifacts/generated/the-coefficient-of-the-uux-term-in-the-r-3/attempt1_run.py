import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Generate or load space-time simulation data for the Kuramoto-Sivashinsky equation
# Domain: x in [0, 100], n=1024 spatial points, t in [0, 100], m=251 time snapshots.
dx = 100.0 / 1024.0
x = np.arange(0, 100, dx)
n = len(x)

t_span = (0.0, 100.0)
t = np.linspace(0.0, 100.0, 251)

# Initial condition: standard KS initial condition used in literature, e.g., u(x,0) = cos(2pi x / 100) * (1 + sin(2pi x / 100))
u0 = np.cos(2.0 * np.pi * x / 100.0) * (1.0 + np.sin(2.0 * np.pi * x / 100.0))

# Spectral method for KS equation integration to ensure stability and accuracy
def ks_rhs(t, u):
    # Aliased pseudospectral derivative or finite difference in Fourier space
    # Let's use high-order finite differences or spectral method via rfft
    k = 2.0 * np.pi * np.fft.rfftfreq(n, d=dx)
    u_hat = np.fft.rfft(u)
    
    # Nonlinear term: u * u_x = 0.5 * (u^2)_x
    # Compute in physical space
    ux = np.fft.irfft(1j * k * u_hat, n=n)
    uux = u * ux
    uux_hat = np.fft.rfft(uux)
    
    # RHS in Fourier space: u_t = - u*u_x - u_xx - u_xxxx
    # -u*u_x -> -uux_hat
    # -u_xx -> -(i*k)^2 u_hat = k^2 u_hat
    # -u_xxxx -> -(i*k)^4 u_hat = -k^4 u_hat
    d_u_hat = -uux_hat + (k**2 - k**4) * u_hat
    return np.fft.irfft(d_u_hat, n=n)

sol = solve_ivp(ks_rhs, t_span, u0, t_eval=t, method='RK45', rtol=1e-6, atol=1e-6)
U = sol.y.T  # shape (m, n) -> (251, 1024)

# Step 2: Compute numerical derivatives of u(x, t) with respect to time and space
# Using central finite differences for spatial derivatives and time derivative
dt = t[1] - t[0]
Ut = np.gradient(U, dt, axis=0)

# Spatial derivatives using central differences
Ux = np.gradient(U, dx, axis=1)
Uxx = np.gradient(Ux, dx, axis=1)
Uxxx = np.gradient(Uxx, dx, axis=1)
Uxxxx = np.gradient(Uxxx, dx, axis=1)

# Step 3: Construct the candidate library matrix Theta(U)
# Candidate library includes: 1, u, u_x, u_xx, u_xxx, u_xxxx, uu_x, u^2, u^2 u_x, etc.
# For KS, typical library: polynomial order up to 2, derivative order up to 4.
# Flatten spatio-temporal grid
U_flat = U.ravel()
Ut_flat = Ut.ravel()

# Build library columns
# 1, u, u_x, u_xx, u_xxx, u_xxxx, u^2, u*u_x, u*u_xx, etc.
# Specifically following PDE-FIND library structure for KS:
columns = []
names = []

# Constant
columns.append(np.ones_like(U_flat))
names.append('1')

# Derivatives and polynomials up to certain degrees
# Let's include u and its derivatives up to 4th order
derivs = [U, Ux, Uxx, Uxxx, Uxxxx]
deriv_names = ['u', 'u_x', 'u_xx', 'u_xxx', 'u_xxxx']

for d, name in zip(derivs, deriv_names):
    columns.append(d.ravel())
    names.append(name)

# Nonlinear terms: u^2, u*u_x, u*u_xx, u^2*u_x, etc.
for d, name in zip(derivs, deriv_names):
    columns.append((U * d).ravel())
    names.append(f'u*{name}')

columns.append((U**2).ravel())
names.append('u^2')

columns.append((U**3).ravel())
names.append('u^3')

Theta = np.column_stack(columns)

# Step 4: Execute the STRidge sparse regression algorithm
def STRidge(Theta, Y, tol, max_iter=100, lambda_reg=1.0):
    n_features = Theta.shape[1]
    # Initial ridge regression
    w = np.linalg.lstsq(Theta.T @ Theta + lambda_reg * np.eye(n_features), Theta.T @ Y, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0
        
        big_inds = ~small_inds
        if np.sum(big_inds) == 0:
            break
            
        w_new = np.zeros(n_features)
        Theta_sub = Theta[:, big_inds]
        w_sub = np.linalg.lstsq(Theta_sub.T @ Theta_sub + lambda_reg * np.eye(np.sum(big_inds)), Theta_sub.T @ Y, rcond=None)[0]
        w_new[big_inds] = w_sub
        
        if np.all(w == w_new):
            break
        w = w_new
        
    return w

# Run STRidge with appropriate tolerance and regularization
xi = STRidge(Theta, Ut_flat, tol=0.1, lambda_reg=0.01)

# Step 5: Extract and output the scalar value corresponding to the coefficient of the uu_x term
# Find index of 'u*u_x'
idx_uux = names.index('u*u_x')
candidate_result = float(xi[idx_uux])

# Write output to candidate.json exactly as required
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))