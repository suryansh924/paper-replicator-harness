import json
import numpy as np
from scipy.integrate import solve_ivp

n = 1024
m = 251
x = np.linspace(0, 100, n, endpoint=False)
dx = x[1] - x[0]
t = np.linspace(0, 100, m)

np.random.seed(0)
u0 = np.cos(2.0 * np.pi * x / 100.0) * (1.0 + np.sin(2.0 * np.pi * x / 100.0))

def ks_rhs(t_val, u):
    u_xx = (np.roll(u, -1) - 2.0 * u + np.roll(u, 1)) / (dx**2)
    u_xxxx = (np.roll(u, -2) - 4.0 * np.roll(u, -1) + 6.0 * u - 4.0 * np.roll(u, 1) + np.roll(u, 2)) / (dx**4)
    u_x = (np.roll(u, -1) - np.roll(u, 1)) / (2.0 * dx)
    return -u * u_x - u_xx - u_xxxx

sol = solve_ivp(ks_rhs, [t[0], t[-1]], u0, t_eval=t, method='RK45', rtol=1e-6, atol=1e-6)
U = sol.y.T  # shape (m, n)

Dt = np.gradient(U, t, axis=0)
Dx = np.gradient(U, x, axis=1)
Dxx = np.gradient(Dx, x, axis=1)
Dxxxx = np.gradient(Dxx, x, axis=1)

U_flat = U.flatten()
Dx_flat = Dx.flatten()
Dxx_flat = Dxx.flatten()
Dxxxx_flat = Dxxxx.flatten()

lib = [
    np.ones_like(U_flat),
    U_flat,
    U_flat**2,
    Dx_flat,
    U_flat * Dx_flat,
    (U_flat**2) * Dx_flat,
    Dxx_flat,
    U_flat * Dxx_flat,
    (U_flat**2) * Dxx_flat,
    Dxxxx_flat,
    U_flat * Dxxxx_flat
]

feature_names = [
    '1', 'u', 'u^2', 
    'u_x', 'u*u_x', 'u^2*u_x', 
    'u_xx', 'u*u_xx', 'u^2*u_xx', 
    'u_xxxx', 'u*u_xxxx'
]

Theta = np.column_stack(lib)
Ut_flat = Dt.flatten()

def STRidge(Theta, Ut, lam, tol, max_iters=20):
    n_features = Theta.shape[1]
    w = np.linalg.lstsq(Theta.T @ Theta + lam * np.identity(n_features), Theta.T @ Ut, rcond=None)[0]
    
    for _ in range(max_iters):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0.0
        
        for ind in range(n_features):
            big_inds = ~small_inds
            big_inds[ind] = True
            sub_Theta = Theta[:, big_inds]
            sub_w = np.linalg.lstsq(sub_Theta.T @ sub_Theta + lam * np.identity(np.sum(big_inds)), sub_Theta.T @ Ut, rcond=None)[0]
            w[:] = 0.0
            w[big_inds] = sub_w
            
    return w

lambdas = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
tols = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]

best_xi = None
min_error = np.inf

for lam in lambdas:
    for tol in tols:
        xi = STRidge(Theta, Ut_flat, lam, tol)
        resid = np.linalg.norm(Theta @ xi - Ut_flat)**2
        sparsity = np.sum(xi != 0)
        score = resid + 10000.0 * sparsity
        if score < min_error:
            min_error = score
            best_xi = xi

xx_idx = feature_names.index('u_xx')
candidate_result = float(best_xi[xx_idx])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))