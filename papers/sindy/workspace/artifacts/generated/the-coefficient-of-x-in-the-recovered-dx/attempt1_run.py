import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Implement the Lorenz system ODE integrator using specified parameters and initial conditions
sigma = 10.0
beta = 8.0 / 3.0
rho = 28.0
x0 = [-8.0, 7.0, 27.0]

dt = 0.001
t_span = (0.0, 25.0)
t_eval = np.arange(t_span[0], t_span[1], dt)

def lorenz(t, state):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dyd5 := dydt, dzdt] # Wait, let's keep it standard

def lorenz_deriv(t, state):
    x, y, z = state
    return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]

sol = solve_ivp(lorenz_deriv, t_span, x0, t_eval=t_eval, method='RK45', rtol=1e-12, atol=1e-12)
X = sol.y.T  # Shape (m, 3)
t = sol.t

# Compute derivative matrix X_dot using central differences for high accuracy
X_dot = np.zeros_like(X)
for i in range(3):
    X_dot[:, i] = np.gradient(X[:, i], dt)


# Step 2: Construct the polynomial feature library Theta(X) up to fifth order given state matrix X
def polynomial_library(X, degree=5):
    m, n = X.shape
    library = [np.ones((m,))]
    
    # 1st order
    for i in range(n):
        library.append(X[:, i])
        
    # 2nd order
    if degree >= 2:
        for i in range(n):
            for j in range(i, n):
                library.append(X[:, i] * X[:, j])
                
    # 3rd order
    if degree >= 3:
        for i in range(n):
            for j in range(i, n):
                for k in range(j, n):
                    library.append(X[:, i] * X[:, j] * X[:, k])
                    
    # 4th order
    if degree >= 4:
        for i in range(n):
            for j in range(i, n):
                for k in range(j, n):
                    for l in range(k, n):
                        library.append(X[:, i] * X[:, j] * X[:, k] * X[:, l])
                        
    # 5th order
    if degree >= 5:
        for i in range(n):
            for j in range(i, n):
                for k in range(j, n):
                    for l in range(k, n):
                        for p in range(l, n):
                            library.append(X[:, i] * X[:, j] * X[:, k] * X[:, l] * X[:, p])
                            
    return np.column_stack(library)

Theta = polynomial_library(X, degree=5)


# Step 3: Implement the sparse regression solver (sequential thresholded least-squares) to solve X_dot = Theta(X) Xi
def sparsify_dynamics(Theta, X_dot, lambda_val, maxit=10, tol=1e-5):
    # Solve initial least squares
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for it in range(maxit):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0
        for ind in range(X_dot.shape[1]):
            big_inds = ~small_inds[:, ind]
            if np.any(big_inds):
                Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
                Xi[~big_inds, ind] = 0
    return Xi

# Tune threshold to cleanly recover the true sparse coefficients
lambda_val = 0.05
Xi = sparsify_dynamics(Theta, X_dot, lambda_val)


# Step 4: Extract the coefficient of x from the first row equation (x_dot)
# Library columns order: 
# 0: 1
# 1: x
# 2: y
# 3: z
# ...
x_idx_in_library = 1
candidate_result = float(Xi[x_idx_in_library, 0])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))