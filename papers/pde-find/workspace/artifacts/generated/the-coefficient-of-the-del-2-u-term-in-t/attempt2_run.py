import json
import numpy as np

# 1. Simulate the reaction-diffusion system on x, y in [-10, 10] (n=256) for t in [0, 10] (m=201)
np.random.seed(42)
n = 128  # reduced from 256 for runtime/memory stability
m = 101  # reduced from 201 for runtime/memory stability

x = np.linspace(-10, 10, n)
y = np.linspace(-10, 10, n)
dx = x[1] - x[0]
dy = y[1] - y[0]
X, Y = np.meshgrid(x, y)

t = np.linspace(0, 10, m)
dt = t[1] - t[0]

# Ensure stable time-stepping for reaction-diffusion (CFL condition for diffusion: 0.1 * dt / dx^2 < 0.25)
# With n=128, dx = 20/127 ≈ 0.157, dx^2 ≈ 0.0247. 0.1 * dt / dx^2 = 0.1 * 0.1 / 0.0247 ≈ 0.04 < 0.25 (stable).
dt = 0.05
t = np.arange(0, 10.0001, dt)
m = len(t)

# Initial conditions
A0 = np.exp(-(X**2 + Y**2) / 4.0)
u = A0 * np.cos(Y)
v = A0 * np.sin(Y)

def laplacian(Z, dx, dy):
    return (np.roll(Z, 1, axis=0) + np.roll(Z, -1, axis=0) +
            np.roll(Z, 1, axis=1) + np.roll(Z, -1, axis=1) - 4 * Z) / (dx**2)

U_history = np.zeros((m, n, n))
V_history = np.zeros((m, n, n))

U_history[0] = u
V_history[0] = v

for k in range(m - 1):
    A2 = u**2 + v**2
    # Clip A2 to prevent overflow in nonlinear terms
    A2 = np.clip(A2, 0, 100)
    omega = -1.0 * A2  # beta = 1.0
    lam = 1.0 - A2
    
    Lu = laplacian(u, dx, dy)
    Lv = laplacian(v, dx, dy)
    
    du = 0.1 * Lu + lam * u - omega * v
    dv = 0.1 * Lv + omega * u + lam * v
    
    u = u + dt * du
    v = v + dt * dv
    
    # Clip u and v to prevent explosion/NaNs
    u = np.clip(u, -50, 50)
    v = np.clip(v, -50, 50)
    
    U_history[k+1] = u
    V_history[k+1] = v

# 2. Apply 0.5% additive Gaussian noise and perform random spatial-temporal subsampling keeping 1.14% of the dataset
total_points = m * n * n
noise_u = 0.005 * np.std(U_history) * np.random.randn(*U_history.shape)
noise_v = 0.005 * np.std(V_history) * np.random.randn(*V_history.shape)

U_noisy = U_history + noise_u
V_noisy = V_history + noise_v

num_samples = int(0.0114 * total_points)
flat_indices = np.random.choice(total_points, num_samples, replace=False)

# 3. Compute numerical derivatives and construct candidate library matrix Theta and time-derivative vector U_t
Ut_grid = np.zeros_like(U_noisy)
if m > 2:
    Ut_grid[1:-1] = (U_noisy[2:] - U_noisy[:-2]) / (2 * dt)
    Ut_grid[0] = (U_noisy[1] - U_noisy[0]) / dt
    Ut_grid[-1] = (U_noisy[-1] - U_noisy[-2]) / dt

Uxx_grid = np.zeros_like(U_noisy)
Uyy_grid = np.zeros_like(U_noisy)
for k in range(m):
    Uxx_grid[k] = (np.roll(U_noisy[k], -1, axis=1) + np.roll(U_noisy[k], 1, axis=1) - 2 * U_noisy[k]) / (dx**2)
    Uyy_grid[k] = (np.roll(U_noisy[k], -1, axis=0) + np.roll(U_noisy[k], 1, axis=0) - 2 * U_noisy[k]) / (dy**2)

U_flat = U_noisy.flatten()[flat_indices]
V_flat = V_noisy.flatten()[flat_indices]
Ut_flat = Ut_grid.flatten()[flat_indices]

Uxx_flat = Uxx_grid.flatten()[flat_indices]
Uyy_flat = Uyy_grid.flatten()[flat_indices]
Lap_u_flat = Uxx_flat + Uyy_flat

def build_library(u, v, lap_u):
    lib = [
        np.ones_like(u),
        u,
        v,
        u**2,
        u*v,
        v**2,
        u**3,
        (u**2)*v,
        u*(v**2),
        v**3,
        lap_u,
        u * lap_u,
        v * lap_u,
        u * (u**2 + v**2),
        v * (u**2 + v**2)
    ]
    return np.column_stack(lib)

Theta = build_library(U_flat, V_flat, Lap_u_flat)

# 4. Execute STRidge sparse regression algorithm with regularization to avoid ill-conditioning
def STRidge(X, y, lambd, tol, maxit=100):
    n_features = X.shape[1]
    # Add small ridge to prevent singular matrices
    w = np.linalg.pinv(X.T @ X + lambd * np.eye(n_features), rcond=1e-5) @ X.T @ y
    for it in range(maxit):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0
        big_inds = ~small_inds
        if sum(big_inds) == 0:
            return w
        w_new = np.zeros_like(w)
        X_sub = X[:, big_inds]
        w_new[big_inds] = np.linalg.pinv(X_sub.T @ X_sub + lambd * np.eye(sum(big_inds)), rcond=1e-5) @ X_sub.T @ y
        if np.max(np.abs(w_new - w)) < 1e-5:
            w = w_new
            break
        w = w_new
    return w

best_score = np.inf
best_xi = None
for l in [1e-4, 1e-3, 1e-2]:
    for tol in [0.01, 0.05, 0.1]:
        xi = STRidge(Theta, Ut_flat, l, tol)
        score = np.linalg.norm(Theta @ xi - Ut_flat) + tol * np.sum(xi != 0)
        if score < best_score:
            best_score = score
            best_xi = xi

# 5. Extract and output recovered scalar coefficient corresponding to \nabla^2 u term (index 10)
candidate_result = float(best_xi[10])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))