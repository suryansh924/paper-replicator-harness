import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Lorenz system ODE simulator
def lorenz_deriv(t, state, sigma, beta, rho):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

sigma = 10.0
beta = 8.0 / 3.0
rho = 28.0
x0 = [-8.0, 7.0, 27.0]

t_start = 0.0
t_end = 20.0
dt = 0.01
t_eval = np.arange(t_start, t_end + dt, dt)

sol = solve_ivp(
    fun=lambda t, s: lorenz_deriv(t, s, sigma, beta, rho),
    t_span=(t_start, t_end),
    y0=x0,
    t_eval=t_eval,
    method='RK45'
)

# X: m x 3 matrix where rows are [x, y, z] at each time step
X = sol.y.T
m = X.shape[0]

# Compute derivatives numerically via central differences matching the time step
# or direct evaluation of the derivative function at state points for consistency.
# Using the derivative function is standard in SINDy when true derivative data is generated,
# or central differences on X. Let's use analytical derivatives at the states for precision:
dX = np.zeros_like(X)
for i in range(m):
    dX[i, :] = lorenz_deriv(t_eval[i], X[i, :], sigma, beta, rho)

# Step 2: Construct the high-dimensional polynomial library function up to 5th order
def build_library(X, max_degree=5):
    m, n = X.shape
    # We will build manually up to 5th order for 3 variables (x, y, z)
    x = X[:, 0]
    y = X[:, 1]
    z = X[:, 2]
    
    library_columns = [np.ones(m)]
    
    # 1st order
    library_columns.extend([x, y, z])
    
    # 2nd order
    if max_degree >= 2:
        library_columns.extend([
            x**2, x*y, x*z, y**2, y*z, z**2
        ])
        
    # 3rd order
    if max_degree >= 3:
        library_columns.extend([
            x**3, x**2*y, x**2*z, x*y**2, x*y*z, x*z**2,
            y**3, y**2*z, y*z**2, z**3
        ])
        
    # 4th order
    if max_degree >= 4:
        library_columns.extend([
            x**4, x**3*y, x**3*z, x**2*y**2, x**2*y*z, x**2*z**2,
            x*y**3, x*y**2*z, x*y*z**2, x*z**3,
            y**4, y**3*z, y**2*z**2, y*z**3, z**4
        ])
        
    # 5th order
    if max_degree >= 5:
        library_columns.extend([
            x**5, x**4*y, x**4*z, x**3*y**2, x**3*y*z, x**3*z**2,
            x**2*y**3, x**2*y**2*z, x**2*y*z**2, x**2*z**3,
            x*y**4, x*y**3*z, x*y**2*z**2, x*y*z**3, x*z**4,
            y**5, y**4*z, y**3*z**2, y**2*z**3, y*z**4, z**5
        ])
        
    Theta = np.column_stack(library_columns)
    
    # Generate names to easily identify indices if needed
    # Let's map out the terms corresponding to Theta columns:
    # Index 0: 1
    # Index 1,2,3: x, y, z
    # Index 4,5,6,7,8,9: x^2, xy, xz, y^2, yz, z^2
    return Theta

Theta = build_library(X, max_degree=5)

# To find the exact index of 'xz', let's trace:
# 0: 1
# 1: x
# 2: y
# 3: z
# 4: x^2
# 5: xy
# 6: xz -> this should be index 6
term_names = []
term_names.append('1')
term_names.extend(['x', 'y', 'z'])
term_names.extend(['x^2', 'xy', 'xz', 'y^2', 'yz', 'z^2'])
# (higher orders follow, but we know xz is at index 6)

# Step 3: Sequential thresholded least-squares sparse regression solver (STLSQ)
def sparsify_dynamics(Theta, dX, lambda_val, max_iter=10, tol=1e-5):
    n_samples, n_features = Theta.shape
    n_targets = dX.shape[1]
    Xi = np.linalg.lstsq(Theta, dX, rcond=None)[0]
    
    for k in range(n_targets):
        small_inds = np.abs(Xi[:, k]) < lambda_val
        Xi[small_inds, k] = 0.0
        for iter_num in range(max_iter):
            big_inds = ~small_inds
            if np.sum(big_inds) == 0:
                break
            Xi_temp = np.zeros((n_features, 1))
            Xi_temp[big_inds, 0] = np.linalg.lstsq(
                Theta[:, big_inds], dX[:, k], rcond=None
            )[0]
            
            new_small_inds = np.abs(Xi_temp[:, 0]) < lambda_val
            if np.all(small_inds == new_small_inds):
                Xi[:, k] = Xi_temp[:, 0]
                break
            small_inds = new_small_inds
            Xi_temp[small_inds, 0] = 0.0
            Xi[:, k] = Xi_temp[:, 0]
            
    return Xi

lambda_val = 0.05
Xi = sparsify_dynamics(Theta, dX, lambda_val)

# Step 4: Extract the specific coefficient value corresponding to the xz term in the second row equation (dy/dt)
# Column index 1 corresponds to dy/dt (second row equation).
# Row index corresponding to 'xz' is 6.
xz_index = term_names.index('xz')
candidate_result = float(Xi[xz_index, 1])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))