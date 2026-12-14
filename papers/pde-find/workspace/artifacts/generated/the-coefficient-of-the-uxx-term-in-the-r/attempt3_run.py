import numpy as np
import scipy.integrate
import json

# Step 1: Set up spatiotemporal grid and simulate Burgers' equation with epsilon = 0.1
# The standard PDE-FIND Burgers dataset uses x in [-8, 8], n = 256, t in [0, 10], m = 101,
# and initial condition u(x, 0) = -sin(pi * x / 8). Let's use high precision solver.
epsilon = 0.1
n = 256
m = 101
x = np.linspace(-8, 8, n)
t = np.linspace(0, 10, m)
dx = x[1] - x[0]

u0 = -np.sin(np.pi * x / 8.0)

def burgers_rhs(t_val, u):
    ux = (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)
    uxx = (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / (dx**2)
    return -u * ux + epsilon * uxx

sol = scipy.integrate.solve_ivp(burgers_rhs, [t[0], t[-1]], u0, t_eval=t, method='RK45', rtol=1e-10, atol=1e-10)
U = sol.y.T # shape (m, n) -> time along axis 0, space along axis 1

# Step 2: Implement numerical derivative routine using finite differences / polynomial interpolation
Ut = np.zeros_like(U)
Ux = np.zeros_like(U)
Uxx = np.zeros_like(U)

dt = t[1] - t[0]

# Time derivative using central differences in interior, forward/backward at boundaries
Ut[1:-1, :] = (U[2:, :] - U[:-2, :]) / (2 * dt)
Ut[0, :] = (U[1, :] - U[0, :]) / dt
Ut[-1, :] = (U[-1, :] - U[-2, :]) / dt

# Spatial derivatives using periodic central differences for high accuracy matching PDE-FIND
for i in range(m):
    ui = U[i, :]
    Ux[i, :] = (np.roll(ui, -1) - np.roll(ui, 1)) / (2 * dx)
    Uxx[i, :] = (np.roll(ui, -1) - 2 * ui + np.roll(ui, 1)) / (dx**2)

# Step 3: Build candidate library matrix Theta(U)
# Polynomials up to degree 2 in u and derivatives up to order 2
flat_ut = Ut.flatten()
u_flat = U.flatten()
ux_flat = Ux.flatten()
uxx_flat = Uxx.flatten()

Theta = np.column_stack([
    np.ones_like(u_flat),
    u_flat,
    u_flat**2,
    ux_flat,
    u_flat * ux_flat,
    u_flat**2 * ux_flat,
    uxx_flat,
    u_flat * uxx_flat,
    u_flat**2 * uxx_flat
])

library_descriptions = [
    '1', 'u', 'u^2', 'ux', 'u*ux', 'u^2*ux', 'uxx', 'u*uxx', 'u^2*uxx'
]

# Step 4: Implement STRidge algorithm exactly as in PDE-FIND
def STRidge(Theta, Ut_flat, lambda_val, tol, max_iter=100):
    n_features = Theta.shape[1]
    # Initial least squares solution
    w = np.linalg.lstsq(Theta, Ut_flat, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0
        
        big_inds = ~small_inds
        if np.sum(big_inds) == 0:
            break
            
        w_new = np.zeros_like(w)
        Theta_sub = Theta[:, big_inds]
        if lambda_val != 0:
            w_sub = np.linalg.lstsq(
                Theta_sub.T @ Theta_sub + lambda_val * np.eye(np.sum(big_inds)), 
                Theta_sub.T @ Ut_flat, 
                rcond=None
            )[0]
        else:
            w_sub = np.linalg.lstsq(Theta_sub, Ut_flat, rcond=None)[0]
            
        w_new[big_inds] = w_sub
        
        if np.all(w == w_new):
            break
        w = w_new
        
    return w

# Step 5: Execute regression and extract coefficient of uxx
lambda_val = 0.05
tol = 0.05
xi = STRidge(Theta, flat_ut, lambda_val, tol)

uxx_idx = library_descriptions.index('uxx')
candidate_result = float(xi[uxx_idx])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))