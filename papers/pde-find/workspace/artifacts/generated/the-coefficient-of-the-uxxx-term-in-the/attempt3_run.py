import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Grid and Initial Condition Setup
n = 512
x = np.linspace(-30, 30, n, endpoint=False)
dx = x[1] - x[0]

m = 201
t_eval = np.linspace(0, 20, m)

def soliton_solution(x, t, c, x0=0):
    phase = 0.5 * np.sqrt(c) * (x - c * t - x0)
    return 0.5 * c * (1.0 / np.cosh(phase))**2

def kdv_rhs(t, u, dx):
    nx = len(u)
    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    
    u_hat = np.fft.fft(u)
    ux_hat = 1j * k * u_hat
    uxxx_hat = (1j * k)**3 * u_hat
    
    ux = np.real(np.fft.ifft(ux_hat))
    uxxx = np.real(np.fft.ifft(uxxx_hat))
    
    return -6.0 * u * ux - uxxx

u0_1 = soliton_solution(x, 0.0, c=2.0, x0=-10.0)
sol_1 = solve_ivp(kdv_rhs, [0, 20], u0_1, t_eval=t_eval, method='RK45', args=(dx,), rtol=1e-8, atol=1e-8)

u0_2 = soliton_solution(x, 0.0, c=3.0, x0=10.0)
sol_2 = solve_ivp(kdv_rhs, [0, 20], u0_2, t_eval=t_eval, method='RK45', args=(dx,), rtol=1e-8, atol=1e-8)

U_1 = sol_1.y.T 
U_2 = sol_2.y.T 

U_combined = np.vstack([U_1, U_2]) 

# Step 2: Derivative Computation Engine
def compute_derivatives(U, dx):
    N_samples, nx = U.shape
    k = 2.0 * np.pi * np.fft.fftfreq(nx, d=dx)
    
    Ut = np.zeros_like(U)
    Ux = np.zeros_like(U)
    Uxx = np.zeros_like(U)
    Uxxx = np.zeros_like(U)
    
    dt = t_eval[1] - t_eval[0]
    m_steps = len(t_eval)
    num_trajectories = N_samples // m_steps
    
    for i in range(num_trajectories):
        U_traj = U[i*m_steps:(i+1)*m_steps, :]
        Ut_traj = np.gradient(U_traj, dt, axis=0)
        Ut[i*m_steps:(i+1)*m_steps, :] = Ut_traj
        
        for j in range(m_steps):
            u_row = U_traj[j, :]
            u_hat = np.fft.fft(u_row)
            Ux[i*m_steps + j, :] = np.real(np.fft.ifft(1j * k * u_hat))
            Uxx[i*m_steps + j, :] = np.real(np.fft.ifft((1j * k)**2 * u_hat))
            Uxxx[i*m_steps + j, :] = np.real(np.fft.ifft((1j * k)**3 * u_hat))
            
    return Ut.flatten(), Ux.flatten(), Uxx.flatten(), Uxxx.flatten(), U.flatten()

Ut_flat, Ux_flat, Uxx_flat, Uxxx_flat, U_flat = compute_derivatives(U_combined, dx)

# Step 3: Library Matrix Constructor
def build_library(U, Ux, Uxx, Uxxx):
    ones = np.ones_like(U)
    library = [
        ones,
        U,
        U**2,
        U**3,
        Ux,
        U * Ux,
        (U**2) * Ux,
        Uxx,
        U * Uxx,
        Uxxx
    ]
    Theta = np.column_stack(library)
    return Theta

Theta = build_library(U_flat, Ux_flat, Uxx_flat, Uxxx_flat)
Y = Ut_flat

# Step 4: STRidge Solver
def STRidge(Theta, Y, lam, tol, max_iters=10):
    n_features = Theta.shape[1]
    w = np.linalg.lstsq(Theta.T.dot(Theta) + lam * np.identity(n_features), Theta.T.dot(Y), rcond=None)[0]
    
    for _ in range(max_iters):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0.0
        
        big_inds = ~small_inds
        if np.sum(big_inds) == 0:
            break
            
        w_new = np.zeros(n_features)
        w_new[big_inds] = np.linalg.lstsq(Theta[:, big_inds].T.dot(Theta[:, big_inds]) + lam * np.identity(np.sum(big_inds)), Theta[:, big_inds].T.dot(Y), rcond=None)[0]
        
        if np.max(np.abs(w - w_new)) < 1e-5:
            w = w_new
            break
        w = w_new
        
    return w

# Step 5: Final Candidate Extraction
tolerances = np.logspace(-5, 0, 50)
best_xi = None
best_score = np.inf

lam = 1e-5

for tol in tolerances:
    xi = STRidge(Theta, Y, lam, tol)
    nonzero = np.sum(xi != 0)
    if nonzero > 0:
        residual = np.linalg.norm(Y - Theta.dot(xi))**2
        score = residual + 1000.0 * nonzero * np.log(Theta.shape[0])
        if score < best_score:
            best_score = score
            best_xi = xi

if best_xi is None:
    best_xi = np.zeros(Theta.shape[1])

candidate_result = float(best_xi[9])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))