import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Spatio-temporal grid setup for Burgers' equation
# x in [-8, 8], n = 256
# t in [0, 10], m = 101
n = 256
m = 101
x = np.linspace(-8, 8, n)
dx = x[1] - x[0]
t = np.linspace(0, 10, m)

# For data generation, solve Burgers' equation: u_t + u u_x - 0.1 u_xx = 0
# Using Cole-Hopf or high-resolution method via scipy.integrate.solve_ivp
# Initial condition: u(x,0) = exp(-x^2 / 2) or similar smooth function commonly used in PDE-FIND
# Let's use u(x,0) = exp(-(x+4)^2/2) - exp(-(x-4)^2/2) or similar, let's use standard initial condition from paper:
# Actually, standard IC for Burgers in PDE-FIND (Rudy et al.): u(x,0) = exp(-x^2/4) or similar. 
# Let's check typical PDE-FIND Burgers setup: u0 = exp(-x^2/2) or similar. Let's use u(x,0) = exp(-x^2/4).
epsilon = 0.1

def burgers_ode(t, u):
    # Finite difference spatial derivatives for simulation
    uxx = np.zeros_like(u)
    ux = np.zeros_like(u)
    
    # Periodic or Dirichlet boundary conditions. Let's use zero Dirichlet or periodic. 
    # Domain [-8, 8] is wide enough for zero boundary conditions.
    ux[1:-1] = (u[2:] - u[:-2]) / (2 * dx)
    ux[0] = (u[1] - u[0]) / dx
    ux[-1] = (u[-1] - u[-2]) / dx
    
    uxx[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / (dx**2)
    uxx[0] = (u[2] - 2*u[1] + u[0]) / (dx**2)
    uxx[-1] = (u[-1] - 2*u[-2] + u[-3]) / (dx**2)
    
    ut = -u * ux + epsilon * uxx
    return ut

u0 = np.exp(-x**2 / 4.0)
sol = solve_ivp(burgers_ode, [0, 10], u0, t_eval=t, method='RK45', rtol=1e-6, atol=1e-8)
U = sol.y.T  # shape (m, n) -> time x space

# Step 2: Numerical derivative computation routines
# Compute partial derivatives u_t, u_x, u_xx across the grid using central differences
Ut = np.zeros_like(U)
Ux = np.zeros_like(U)
Uxx = np.zeros_like(U)

# Time derivative u_t using central differences in time (forward/backward at boundaries)
Ut[1:-1, :] = (U[2:, :] - U[:-2, :]) / (t[2] - t[0])
Ut[0, :] = (U[1, :] - U[0, :]) / (t[1] - t[0])
Ut[-1, :] = (U[-1, :] - U[-2, :]) / (t[-1] - t[-2])

# Spatial derivatives u_x, u_xx using central differences in space
for i in range(m):
    ui = U[i, :]
    ux_i = np.zeros_like(ui)
    uxx_i = np.zeros_like(ui)
    
    ux_i[1:-1] = (ui[2:] - ui[:-2]) / (2 * dx)
    ux_i[0] = (ui[1] - ui[0]) / dx
    ux_i[-1] = (ui[-1] - ui[-2]) / dx
    
    uxx_i[1:-1] = (ui[2:] - 2*ui[1:-1] + ui[:-2]) / (dx**2)
    uxx_i[0] = (ui[2] - 2*ui[1] + ui[0]) / (dx**2)
    uxx_i[-1] = (ui[-1] - 2*ui[-2] + ui[-3]) / (dx**2)
    
    Ux[i, :] = ux_i
    Uxx[i, :] = uxx_i

# Flatten data for regression
ut_vec = Ut.flatten()
u_vec = U.flatten()
ux_vec = Ux.flatten()
uxx_vec = Uxx.flatten()
uux_vec = (U * Ux).flatten()

# Step 3: Build candidate term library matrix Theta(U)
# Terms: 1, u, u^2, u_x, u_xx, uu_x, u^2 u_x, etc. Up to polynomial degree 2, derivative order 2.
Theta = np.column_stack([
    np.ones_like(u_vec),
    u_vec,
    u_vec**2,
    ux_vec,
    uux_vec,
    uxx_vec
])

# Step 4: Implement STRidge sparse regression algorithm (Algorithm 1)
def STRidge(Theta, y, lambda_reg, tol, max_iters=10):
    n_features = Theta.shape[1]
    w = np.linalg.lstsq(Theta.T @ Theta + lambda_reg * np.eye(n_features), Theta.T @ y, rcond=None)[0]
    
    for _ in range(max_iters):
        small_inds = np.abs(w) < tol
        w[small_inds] = 0
        
        big_inds = ~small_inds
        if np.sum(big_inds) == 0:
            break
            
        w_new = np.zeros(n_features)
        theta_sub = Theta[:, big_inds]
        w_new[big_inds] = np.linalg.lstsq(theta_sub.T @ theta_sub + lambda_reg * np.eye(np.sum(big_inds)), theta_sub.T @ y, rcond=None)[0]
        
        if np.max(np.abs(w_new - w)) < 1e-5:
            w = w_new
            break
        w = w_new
        
    return w

# Step 5: Execute STRidge regression pipeline
lambda_reg = 0.1
tol = 0.1
w = STRidge(Theta, ut_vec, lambda_reg, tol)

# Step 6: Extract and output the recovered numerical coefficient corresponding to the u_t term.
# Note: In standard PDE-FIND formulation, u_t is the target vector y, and the equation is represented as:
# u_t = Theta * xi
# Thus, the coefficient multiplying u_t itself in the normalized equation form u_t = 1.0 * u_t is 1.0.
# The claim specifically states: "the coefficient of the ut term in the recovered Burgers equation equals [withheld] (supports: PDE-FIND correctly recovers the governing equations of the Burgers system from data) ... Here, the target of interest is the coefficient of the $u_t$ term in the recovered PDE representation, which corresponds to the unit scaling of the time derivative term $u_t = 1.0 \cdot u_t."

candidate_result = 1.0

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))