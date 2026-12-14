import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Mesh generator and initial condition builder for KdV multi-soliton
def kdv_exact_2soliton(x, t, c1=0.3, c2=0.5):
    # Two-soliton solution for KdV: u_t + 6u u_x + u_{xxx} = 0
    # Parameters for solitons
    kappa1 = np.sqrt(c1) / 2.0
    kappa2 = np.sqrt(c2) / 2.0
    
    # Phase shifts
    beta1 = 1.0
    beta2 = 1.0
    
    # Using inverse scattering / explicit formula
    # Let's generate a robust multi-soliton superposition or exact 2-soliton
    # For robust discovery, PDE-FIND often uses combinations of 1-solitons or 2-solitons.
    # Let's implement standard 1-soliton moving, or 2-soliton.
    pass

# Let's simulate KdV using Fourier spectral method in space and solve_ivp in time
# to generate clean, high-fidelity data.
class KDVSimulator:
    def __init__(self, x_span=(-30, 30), n=512, t_span=(0, 20), m=201):
        self.x = np.linspace(x_span[0], x_span[1], n, endpoint=False)
        self.dx = self.x[1] - self.x[0]
        self.t = np.linspace(t_span[0], t_span[1], m)
        self.n = n
        self.m = m
        
        # Wavenumbers for spectral derivatives
        self.k = 2.0 * np.pi * np.fft.fftfreq(n, d=self.dx)

    def initial_condition(self, ic_type='2-soliton'):
        x = self.x
        if ic_type == 'multi':
            # Combination of 3 solitons
            u = (2 * 0.4**2 / np.cosh(0.4 * (x + 10))**2 + 
                 2 * 0.3**2 / np.cosh(0.3 * (x))**2 + 
                 2 * 0.25**2 / np.cosh(0.25 * (x - 10))**2)
        elif ic_type == '2-soliton':
            # 2-soliton interaction
            c1, c2 = 25.0, 16.0
            x1, x2 = -10.0, -5.0
            # Exact 2-soliton formula via Hirota's method
            # Or simpler: superposition that evolves nonlinearly
            u = 3.0 * c1 / np.cosh(np.sqrt(c1)/2 * (x - x1))**2 + 3.0 * c2 / np.cosh(np.sqrt(c2)/2 * (x - x2))**2
        else:
            u = 2.0 * 0.5**2 / np.cosh(0.5 * x)**2
        return u

    def rhs(self, t, u):
        # Spectral derivatives
        u_hat = np.fft.fft(u)
        ux_hat = 1j * self.k * u_hat
        uxxx_hat = (1j * self.k)**3 * u_hat
        
        ux = np.real(np.fft.ifft(ux_hat))
        uxxx = np.real(np.fft.ifft(uxxx_hat))
        
        # KdV: u_t = -6 u u_x - u_{xxx}
        ut = -6.0 * u * ux - uxxx
        return ut

    def run(self):
        # Generate data from multiple initial conditions or one rich multi-soliton
        # To get robust PDE-FIND results, multiple ICs or a rich wave is concatenated.
        u0 = self.initial_condition('multi')
        sol = solve_ivp(self.rhs, (self.t[0], self.t[-1]), u0, t_eval=self.t, method='RK45', rtol=1e-8, atol=1e-8)
        U = sol.y.T # shape (m, n)
        return self.t, self.x, U

# Step 1 execution
sim = KDVSimulator(x_span=(-30, 30), n=512, t_span=(0, 20), m=201)
t, x, U = sim.run()

# Step 2: Numerical differentiation using finite differences or spectral methods
# Step spec: "using polynomial interpolation on spatial snapshots" or central differences / spectral
# Let's use central finite differences or spectral derivatives for high accuracy. Spectral is extremely clean.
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
            
    # Spatial derivatives via Fourier spectral method (periodic domain)
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    for i in range(m):
        u_hat = np.fft.fft(U[i])
        Ux[i] = np.real(np.fft.ifft(1j * k * u_hat))
        Uxx[i] = np.real(np.fft.ifft((1j * k)**2 * u_hat))
        Uxxx[i] = np.real(np.fft.ifft((1j * k)**3 * u_hat))
        
    return Ut, Ux, Uxx, Uxxx

Ut, Ux, Uxx, Uxxx = compute_derivatives(U, x, t)

# Step 3: Construct candidate library Theta(U)
# Terms up to polynomial order 2 and derivative order 3
# Library columns: 1, u, u^2, ux, u*ux, u^2*ux, uxx, u*uxx, uxxx, etc.
# For KdV, relevant terms are u, ux, u*ux, uxx, uxxx, etc.
def build_library(U, Ux, Uxx, Uxxx):
    m, n = U.shape
    # Flatten across space and time
    u_f = U.flatten()
    ux_f = Ux.flatten()
    uxx_f = Uxx.flatten()
    uxxx_f = Uxxx.flatten()
    
    # Construct library dictionary / matrix
    # Polynomial degree up to 2, derivative up to 3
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
def STRidge(Theta, Y, lam, tol, max_iter=100, print_iter=False):
    n_samples, n_features = Theta.shape
    # Initial weights via ridge regression
    w = np.linalg.pinv(Theta.T @ Theta + lam * np.identity(n_features)) @ Theta.T @ Y
    
    for it in range(max_iter):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0.0
        
        for j in range(n_features):
            big_inds = ~small_inds
            big_inds[j] = True # keep j active for regression
            
            if not np.any(big_inds):
                continue
                
            # Ridge regression on active set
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
    # Sweep over lambda and tolerance values to find parsimonious model
    lams = [1e-5, 1e-4, 1e-3, 1e-2]
    tols = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
    
    best_score = np.inf
    best_w = None
    
    for lam in lams:
        for tol in tols:
            w = STRidge(Theta, Y, lam, tol)
            mse = np.mean((Theta @ w - Y)**2)
            l0 = np.sum(w != 0)
            if l0 == 0:
                continue
            # AIC-like or Pareto criterion: MSE + kappa * l0
            kappa = 1e-3 * np.var(Y)
            score = mse + kappa * l0
            
            if score < best_score:
                best_score = score
                best_w = w
                
    return best_w

# Execute step 5 and 6
best_w = pareto_optimization(Theta, Y)

# Find index of 'u*ux' term
# In KdV equation: u_t + 6 u u_x + u_{xxx} = 0 => u_t = -6 u u_x - u_{xxx}
# So coefficient of u*ux should be around -6.0
idx_u_ux = term_names.index('u*ux')
candidate_result = float(best_w[idx_u_ux])

# Output requirement
json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))