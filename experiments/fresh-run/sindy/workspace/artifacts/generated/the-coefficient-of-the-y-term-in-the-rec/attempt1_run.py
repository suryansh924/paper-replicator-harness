import numpy as np
from scipy.integrate import solve_ivp
from itertools import combinations_with_replacement
import json

# Step 1: Implement the Lorenz system ODE RHS function
def lorenz_rhs(t, state, sigma=10.0, beta=8.0/3.0, rho=28.0):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

# Step 2: Implement numerical simulation routine
t_span = (0.0, 20.0)
dt = 0.01
t_eval = np.arange(t_span[0], t_span[1] + dt, dt)
initial_state = [-8.0, 7.0, 27.0]

sol = solve_ivp(lorenz_rhs, t_span, initial_state, t_eval=t_eval, method='RK45')
X = sol.y.T  # shape (m, 3), where m = 2001

# Compute derivative matrix X_dot using the RHS function directly on the states
# (Alternatively, finite differences can be used, but evaluating RHS is exact for the sampled states)
m_samples = X.shape[0]
X_dot = np.zeros_like(X)
for i in range(m_samples):
    X_dot[i] = lorenz_rhs(0, X[i])

# Step 3: Implement polynomial library generator Theta(X) up to fifth order
def polynomial_library(X, max_degree=5):
    m, n = X.shape
    library_columns = []
    library_descriptions = []
    
    # Constant term
    library_columns.append(np.ones((m, 1)))
    library_descriptions.append("1")
    
    for degree in range(1, max_degree + 1):
        # Generate all combinations of indices with replacement for variables 0, 1, ..., n-1
        for combs in combinations_with_replacement(range(n), degree):
            col = np.prod(X[:, combs], axis=1, keepdims=True)
            library_columns.append(col)
            library_descriptions.append(combs)
            
    Theta = np.hstack(library_columns)
    return Theta, library_descriptions

Theta, library_descriptions = polynomial_library(X, max_degree=5)

# Step 4: Sparse Regression (Sequential Thresholded Least-Squares)
def sparsify_dynamics(Theta, X_dot, lambda_val, max_iter=10, tol=1e-5):
    n_states = X_dot.shape[1]
    n_lib = Theta.shape[1]
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0.0
        
        for ind in range(n_states):
            big_inds = ~small_inds[:, ind]
            if np.any(big_inds):
                Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
                Xi[~big_inds, ind] = 0.0
                
    return Xi

lambda_val = 0.05
Xi = sparsify_dynamics(Theta, X_dot, lambda_val)

# Step 5: Execute full pipeline and extract coefficient of the y term in the recovered dy/dt equation
# X_dot has columns corresponding to [dx/dt, dy/dt, dz/dt]. Thus y equation is index 1 (Xi[:, 1]).
# Linear term 'y' corresponds to state variable y (index 1 in state vector [x, y, z]), degree 1, combination (1,).
y_term_index = None
for idx, desc in enumerate(library_descriptions):
    if desc == (1,):
        y_term_index = idx
        break

candidate_result = float(Xi[y_term_index, 1])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))