import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Set up the space-time grid parameters and generate U using Fourier spectral method
# for stability in Kuramoto-Sivashinsky to avoid stiffness issues with finite difference solve_ivp.
n = 1024
L = 100.0
x = np.linspace(0, L, n, endpoint=False)
dx = x[1] - x[0]
t = np.linspace(0, 100, 251)

np.random.seed(0)
# Initial condition typical for KS equation
u0 = np.cos(2.0 * np.pi * x / L) * (1.0 + np.sin(2.0 * np.pi * x / L))

# Spectral setup for KS equation
k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
k2 = k**2
k4 = k2**2

def ks_rhs_fourier(t, u_hat):
    u = np.real(np.fft.ifft(u_hat))
    u_x = np.real(np.fft.ifft(1j * k * u_hat))
    nonlinear_hat = np.fft.fft(u * u_x)
    return -0.5 * 1j * k * nonlinear_hat + k2 * u_hat - k4 * u_hat

u0_hat = np.fft.fft(u0)
sol = solve_ivp(ks_rhs_fourier, [t[0], t[-1]], u0_hat, t_eval=t, method='RK45', rtol=1e-6, atol=1e-6)

# Convert back to physical space
U = np.zeros((len(t), n))
for i, u_hat in enumerate(sol.y.T):
    U[i, :] = np.real(np.fft.ifft(u_hat))

# Step 2: Implement numerical derivative module using spectral derivatives for accuracy
Dt = np.zeros_like(U)
for i in range(len(t)):
    Dt[i, :] = np.real(np.fft.ifft(1j * k * np.fft.fft(U[i, :]))) # temporary placeholder, updated below via temporal finite diff or spectral

# Better time derivative using central differences in time
Dt = np.gradient(U, t, axis=0)

Dx = np.zeros_like(U)
Dxx = np.zeros_like(U)
Dxxxx = np.zeros_like(U)
for i in range(len(t)):
    ui_hat = np.fft.fft(U[i, :])
    Dx[i, :] = np.real(np.fft.ifft(1j * k * ui_hat))
    Dxx[i, :] = np.real(np.fft.ifft(-k2 * ui_hat))
    Dxxxx[i, :] = np.real(np.fft.ifft(k4 * ui_hat))

# Step 3: Construct the library matrix Theta(U)
U_flat = U.flatten()
Dx_flat = Dx.flatten()
Dxx_flat = Dxx.flatten()
Dxxxx_flat = Dxxxx.flatten()
UUx_flat = (U * Dx).flatten()

lib = [
    np.ones_like(U_flat),
    U_flat,
    U_flat**2,
    Dx_flat,
    UUx_flat,
    Dxx_flat,
    U_flat * Dxx_flat,
    Dxxxx_flat,
    U_flat * Dxxxx_flat
]

feature_names = [
    '1', 'u', 'u^2', 
    'u_x', 'uu_x', 
    'u_xx', 'u*u_xx', 
    'u_xxxx', 'u*u_xxxx'
]

Theta = np.column_stack(lib)
Ut_flat = Dt.flatten()

# Step 4: Implement STRidge optimization algorithm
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
            if np.sum(big_inds) == 0:
                break
            sub_w = np.linalg.lstsq(sub_Theta.T @ sub_Theta + lam * np.identity(np.sum(big_inds)), sub_Theta.T @ Ut, rcond=None)[0]
            w[:] = 0.0
            w[big_inds] = sub_w
            
    return w

# Step 5: Execute full PDE-FIND pipeline with Pareto optimization balancing residual and sparsity
lambdas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
tols = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0]

best_xi = None
min_error = np.inf

for lam in lambdas:
    for tol in tols:
        xi = STRidge(Theta, Ut_flat, lam, tol)
        resid = np.linalg.norm(Theta @ xi - Ut_flat)**2
        sparsity = np.sum(xi != 0)
        # We expect u_t + uu_x + u_xx + u_xxxx = 0, so coefficients should be near 1.0 or -1.0 depending on sign convention
        score = resid + 1000.0 * sparsity
        if score < min_error:
            min_error = score
            best_xi = xi

# Step 6: Extract and output recovered scalar value for u_xx term
xx_idx = feature_names.index('u_xx')
candidate_result = float(best_xi[xx_idx])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))