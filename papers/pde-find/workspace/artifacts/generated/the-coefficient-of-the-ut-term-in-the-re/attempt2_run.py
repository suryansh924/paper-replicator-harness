import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Mesh generator and initial condition builder for KdV multi-soliton
class KDVSimulator:
    def __init__(self, x_span=(-30, 30), n=512, t_span=(0, 20), m=201):
        self.x = np.linspace(x_span[0], x_span[1], n, endpoint=False)
        self.dx = self.x[1] - self.x[0]
        self.t = np.linspace(t_span[0], t_span[1], m)
        self.n = n
        self.m = m
        self.k = 2.0 * np.pi * np.fft.fftfreq(n, d=self.dx)

    def initial_condition(self):
        x = self.x
        # Combination of solitons as standard in PDE-FIND KdV examples
        u = (2.0 * 0.5**2 / np.cosh(0.5 * (x + 10.0))**2 + 
             2.0 * 0.4**2 / np.cosh(0.4 * (x + 2.0))**2 + 
             2.0 * 0.3**2 / np.cosh(0.3 * (x - 10.0))**2)
        return u

    def rhs(self, t, u):
        u_hat = np.fft.fft(u)
        ux_hat = 1j * self.k * u_hat
        uxxx_hat = (1j * self.k)**3 * u_hat
        
        ux = np.real(np.fft.ifft(ux_hat))
        uxxx = np.real(np.fft.ifft(uxxx_hat))
        
        ut = -6.0 * u * ux - uxxx
        return ut

    def run(self):
        u0 = self.initial_condition()
        sol = solve_ivp(self.rhs, (self.t[0], self.t[-1]), u0, t_eval=self.t, method='RK45', rtol=1e-9, atol=1e-9)
        U = sol.y.T # shape (m, n)
        return self.t, self.x, U

sim = KDVSimulator()
t, x, U = sim.run()

# Step 2: Numerical differentiation using polynomial interpolation on spatial snapshots
def compute_derivatives(U, x, t):
    m, n = U.shape
    dx = x[1] - x[0]
    dt = t[1] - t[0]
    
    Ut = np.zeros_like(U)
    Ux = np.zeros_like(U)
    Uxx = np.zeros_like(U)
    Uxxx = np.zeros_like(U)
    
    # Time derivative via central/forward/backward differences
    for i in range(m):
        if i == 0:
            Ut[i] = (-3.0*U[i] + 4.0*U[i+1] - U[i+2]) / (2.0*dt)
        elif i == m - 1:
            Ut[i] = (3.0*U[i] - 4.0*U[i-1] + U[i-2]) / (2.0*dt)
        else:
            Ut[i] = (U[i+1] - U[i-1]) / (2.0*dt)
            
    # Spatial derivatives via polynomial interpolation (Fourier spectral method on periodic domain)
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    for i in range(m):
        u_hat = np.fft.fft(U[i])
        Ux[i] = np.real(np.fft.ifft(1j * k * u_hat))
        Uxx[i] = np.real(np.fft.ifft((1j * k)**2 * u_hat))
        Uxxx[i] = np.real(np.fft.ifft((1j * k)**3 * u_hat))
        
    return Ut, Ux, Uxx, Uxxx

Ut, Ux, Uxx, Uxxx = compute_derivatives(U, x, t)

# Step 3: Construct candidate library Theta(U)
def build_library(U, Ux, Uxx, Uxxx):
    u_f = U.flatten()
    ux_f = Ux.flatten()
    uxx_f = Uxx.flatten()
    uxxx_f = Uxxx.flatten()
    
    library = [
        np.ones_like(u_f),
        u_f,
        u_f**2,
        ux_f,
        u_f * ux_f,
        u_f**2 * ux_f,
        uxx_f,
        u_f * uxx_f,
        uxxx_f,
        u_f * uxxx_f
    ]
    term_names = ['1', 'u', 'u^2', 'ux', 'u*ux', 'u^2*ux', 'uxx', 'u*uxx', 'uxxx', 'u*uxxx']
    Theta = np.column_stack(library)
    return Theta, term_names

Theta, term_names = build_library(U, Ux, Uxx, Uxxx)
Y = Ut.flatten()

# Step 4: STRidge algorithm (Sequential Threshold Ridge Regression)
def STRidge(Theta, Y, lam, tol, max_iter=100):
    n_samples, n_features = Theta.shape
    w = np.linalg.pinv(Theta.T @ Theta + lam * np.identity(n_features)) @ Theta.T @ Y
    
    for it in range(max_iter):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0.0
        
        for j in range(n_features):
            big_inds = ~small_inds
            big_inds[j] = True 
            
            if not np.any(big_inds):
                continue
                
            Theta_sub = Theta[:, big_inds]
            w_sub = np.linalg.pinv(Theta_sub.T @ Theta_sub + lam * np.identity(np.sum(big_inds))) @ Theta_sub.T @ Y
            
            w_new = np.zeros(n_features)
            w_new[big_inds] = w_sub
            
            if np.max(np.abs(w_new - w)) < 1e-5:
                w = w_new
                break
            w = w_new
            
    return w

# Step 5: Outer Pareto optimization loop (minimizing residual plus kappa * L0 norm)
def pareto_optimization(Theta, Y):
    lams = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    tols = [0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
    
    best_score = np.inf
    best_w = None
    
    for lam in lams:
        for tol in tols:
            w = STRidge(Theta, Y, lam, tol)
            mse = np.mean((Theta @ w - Y)**2)
            l0 = np.sum(w != 0)
            if l0 == 0:
                continue
            kappa = 1e-2 * np.var(Y)
            score = mse + kappa * l0
            
            if score < best_score:
                best_score = score
                best_w = w
                
    if best_w is None:
        best_w = np.zeros(Theta.shape[1])
    return best_w

# Step 6: Execute complete pipeline and output scalar value
best_w = pareto_optimization(Theta, Y)
idx_u_ux = term_names.index('u*ux')
candidate_result = float(best_w[idx_u_ux])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))