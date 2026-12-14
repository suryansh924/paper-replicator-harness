import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Generate or load space-time simulation data for the Kuramoto-Sivashinsky equation
# Domain: x in [0, 100], n=1024 spatial points, t in [0, 100], m=251 time snapshots.
dx = 100.0 / 1024.0
x = np.arange(0, 1024) * dx
n = len(x)

t_span = (0.0, 100.0)
t = np.linspace(0.0, 100.0, 251)

# Initial condition: standard KS initial condition used in literature / PDE-FIND
# u0 = cos(x/16) * (1 + sin(x/16)) or similar, let's use the exact standard PDE-FIND initial condition:
# In many PDE-FIND implementations, u(x,0) = cos(2*pi*x/L)*(1 + sin(2*pi*x/L)) or generated via chaotic seed.
# Let's use u0 = np.cos(x/16.0)*(1.0 + np.sin(x/16.0)) which is standard for 0..100.
u0 = np.cos(x / 16.0) * (1.0 + np.sin(x / 16.0))

# Spectral method for KS equation integration to ensure stability and accuracy
k = 2.0 * np.pi * np.fft.rfftfreq(n, d=dx)

def ks_rhs(t, u):
    u_hat = np.fft.rfft(u)
    ux = np.fft.irfft(1j * k * u_hat, n=n)
    uux = u * ux
    uux_hat = np.fft.rfft(uux)
    d_u_hat = -uux_hat + (k**2 - k**4) * u_hat
    return np.fft.irfft(d_u_hat, n=n)

sol = solve_ivp(ks_rhs, t_span, u0, t_eval=t, method='RK45', rtol=1e-7, atol=1e-7)
U = sol.y.T  # shape (m, n) -> (251, 1024)

# Step 2: Compute numerical derivatives of u(x, t) with respect to time and space
dt = t[1] - t[0]
Ut = np.gradient(U, dt, axis=0)

# Spatial derivatives using central differences (fourth order or second order via np.gradient)
Ux = np.gradient(U, dx, axis=1)
Uxx = np.gradient(Ux, dx, axis=1)
Uxxx = np.gradient(Uxx, dx, axis=1)
Uxxxx = np.gradient(Uxxx, dx, axis=1)

# Step 3: Construct the candidate library matrix Theta(U)
U_flat = U.ravel()
Ut_flat = Ut.ravel()

columns = []
names = []

# Constant
columns.append(np.ones_like(U_flat))
names.append('1')

derivs = [U, Ux, Uxx, Uxxx, Uxxxx]
deriv_names = ['u', 'u_x', 'u_xx', 'u_xxx', 'u_xxxx']

for d, name in zip(derivs, deriv_names):
    columns.append(d.ravel())
    names.append(name)

for d, name in zip(derivs, deriv_names):
    columns.append((U * d).ravel())
    names.append(f'u*{name}')

columns.append((U**2).ravel())
names.append('u^2')

columns.append((U**3).ravel())
names.append('u^3')

Theta = np.column_stack(columns)

# Step 4: Execute the STRidge sparse regression algorithm
def STRidge(Theta, Y, tol, max_iter=100, lambda_reg=1e-5):
    n_features = Theta.shape[1]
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

xi = STRidge(Theta, Ut_flat, tol=0.1, lambda_reg=1e-5)

# Step 5: Extract and output the scalar value corresponding to the coefficient of the uu_x term
idx_uux = names.index('u*u_x')
candidate_result = float(xi[idx_uux])

json.dump({"candidate.json": candidate_result} if False else {"candidate_result": candidate_result}, open("candidate.json", "w"))