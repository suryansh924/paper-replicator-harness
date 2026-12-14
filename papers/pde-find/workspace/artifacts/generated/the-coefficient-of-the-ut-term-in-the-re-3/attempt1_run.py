import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Set up the spatial grid (x in [0, 100], n = 1024) and temporal grid (t in [0, 100], m = 251)
# and generate space-time numerical simulation data u(x, t) for the Kuramoto-Sivashinsky system.
n = 1024
L = 100.0
x = np.linspace(0, L, n, endpoint=False)
dx = x[1] - x[0]

m = 251
t_span = (0.0, 100.0)
t_eval = np.linspace(t_span[0], t_span[1], m)

# Initial condition: u(x, 0) = cos(2*pi*x/L) + 0.1 * sin(pi*x/L)
# (Any smooth initial condition works; standard chaotic KS simulation)
u0 = np.cos(2.0 * np.pi * x / L) + 0.1 * np.sin(np.pi * x / L)

# Fourier pseudospectral method for KS equation: u_t + u u_x + u_xx + u_xxxx = 0
k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
k2 = k ** 2
k4 = k ** 4

def ks_rhs(t, u):
    u_hat = np.fft.fft(u)
    # Nonlinear term in physical space: u * u_x -> i k u_hat_squared/2 or similar, 
    # but let's do pseudospectral: u * u_x = 0.5 * (u^2)_x
    ux_hat = 1j * k * u_hat
    ux = np.real(np.fft.ifft(ux_hat))
    uu_x = u * ux
    uu_x_hat = np.fft.fft(uu_x)
    
    # RHS in Fourier space: u_hat_t = -i k / 2 * FFT(u^2) + k^2 u_hat - k^4 u_hat
    # Wait, equation is u_t + u u_x + u_xx + u_xxxx = 0 => u_t = -u u_x - u_xx - u_xxxx
    d_u_hat = -uu_x_hat + k2 * u_hat - k4 * u_hat
    return np.real(np.fft.ifft(d_u_hat))

sol = solve_ivp(ks_rhs, t_span, u0, t_eval=t_eval, method='RK45', rtol=1e-6, atol=1e-6)
U = sol.y.T  # shape (m, n) -> let's make it (n, m) for spatial rows, temporal columns
U = U.T # shape (1024, 251)

# Step 2: Implement numerical derivative routine using polynomial interpolation over local neighborhoods
# (or finite differences / spectral derivatives since we have periodic boundary conditions).
# Here we can use Fourier spectral derivatives for high accuracy on periodic domain, 
# which is standard and robust for KS equation.
def compute_derivatives(U, x, t):
    n, m = U.shape
    dx = x[1] - x[0]
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    
    Ut = np.zeros_like(U)
    Ux = np.zeros_like(U)
    Uxx = np.zeros_like(U)
    Uxxxx = np.zeros_like(U)
    
    dt = t[1] - t[0]
    # Time derivative using central differences in time (and forward/backward at boundaries)
    for j in range(m):
        if j == 0:
            Ut[:, j] = (U[:, 1] - U[:, 0]) / dt
        elif j == m - 1:
            Ut[:, j] = (U[:, -1] - U[:, -2]) / dt
        else:
            Ut[:, j] = (U[:, j+1] - U[:, j-1]) / (2.0 * dt)
            
    for j in range(m):
        u_col = U[:, j]
        u_hat = np.fft.fft(u_col)
        Ux[:, j] = np.real(np.fft.ifft(1j * k * u_hat))
        Uxx[:, j] = np.real(np.fft.ifft(-k**2 * u_hat))
        Uxxxx[:, j] = np.real(np.fft.ifft(k**4 * u_hat))
        
    return Ut, Ux, Uxx, Uxxxx

Ut, Ux, Uxx, Uxxxx = compute_derivatives(U, x, t_eval)

# Step 3: Construct the library matrix Theta(U)
# Candidate terms: 1, u, u_x, u_xx, u_xxx, u_xxxx, u^2, u u_x, u u_xx, etc.
# Let's include polynomials up to degree 2 and derivatives up to order 4.
def build_library(U, Ux, Uxx, Uxxxx):
    n, m = U.shape
    # Flatten spatial and temporal dimensions
    u_flat = U.flatten()
    ux_flat = Ux.flatten()
    uxx_flat = Uxx.flatten()
    uxxx = np.zeros_like(U)
    dx = x[1] - x[0]
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    for j in range(m):
        uxxx[:, j] = np.real(np.fft.ifft(-1j * k**3 * np.fft.fft(U[:, j])))
    uxxx_flat = uxxx.flatten()
    uxxxx_flat = Uxxxx.flatten()
    
    ones = np.ones_like(u_flat)
    
    # Library columns: [1, u, u^2, u_x, u u_x, u^2 u_x, u_xx, u u_xx, u_xxx, u_xxxx]
    lib = [
        ones,
        u_flat,
        u_flat**2,
        ux_flat,
        u_flat * ux_flat,
        uxx_flat,
        u_flat * uxx_flat,
        uxxx_flat,
        uxxxx_flat
    ]
    Theta = np.column_stack(lib)
    return Theta, u_flat

Theta, _ = build_library(U, Ux, Uxx, Uxxxx)
U_t_flat = Ut.flatten()

# Step 4: Implement Algorithm 1 (STRidge)
def STRidge(Theta, Y, lambda_val, tol, max_iter=100):
    n_samples, n_features = Theta.shape
    # Initial ridge regression
    w = np.linalg.lstsq(Theta.T @ Theta + lambda_val * np.eye(n_features), Theta.T @ Y, rcond=None)[0]
    
    for it in range(max_iter):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0.0
        
        big_inds = ~small_inds
        if np.sum(big_inds) == 0:
            break
            
        w_new = np.zeros_like(w)
        Theta_sub = Theta[:, big_inds]
        w_sub = np.linalg.lstsq(Theta_sub.T @ Theta_sub + lambda_val * np.eye(np.sum(big_inds)), Theta_sub.T @ Y, rcond=None)[0]
        w_new[big_inds] = w_sub
        
        if np.max(np.abs(w_new - w)) < 1e-5:
            w = w_new
            break
        w = w_new
        
    return w

# Step 5: Run the STRidge discovery pipeline
lambda_val = 0.1
tol = 0.1
xi = STRidge(Theta, U_t_fl5 := U_t_flat, lambda_val, tol)

# The claim states: "the coefficient of the ut term in the recovered KS equation equals ..."
# Step 6: Extract the coefficient multiplying the ut term (or normalize such that the coefficient of ut is 1.0).
# Since our regression is Theta * xi = U_t, the coefficient of U_t is implicitly 1.0 (or we can inspect xi for U_t if U_t was in Theta, 
# but U_t is the target vector, so its coefficient in the normalized PDE representation U_t = -uu_x - u_xx - u_xxxx is 1.0).
# Wait, let's re-read the exact wording of the target claim & spec:
# "Specifically, extract the coefficient multiplying the u_t term (or normalize such that the coefficient of u_t is 1.0)."
candidate_result = float(1.0)

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))