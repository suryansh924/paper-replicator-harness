import numpy as np
import json
from itertools import combinations_with_replacement

def lorenz_deriv(state, sigma=10.0, beta=8.0/3.0, rho=28.0):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return np.array([dxdt, dydt, dzdt])

# Step 1: Simulator
def simulate_lorenz(t_span=(0.0, 20.0), dt=0.01, x0=(-8.0, 7.0, 27.0), sigma=10.0, beta=8.0/3.0, rho=28.0):
    t = np.arange(t_span[0], t_span[1] + dt, dt)
    m = len(t)
    X = np.zeros((m, 3))
    X_dot = np.zeros((m, 3))
    
    state = np.array(x0, dtype=float)
    for i in range(m):
        X[i] = state
        X_dot[i] = lorenz_deriv(state, sigma, beta, rho)
        
        # RK4 step
        k1 = lorenz_deriv(state, sigma, beta, rho)
        k2 = lorenz_deriv(state + 0.5 * dt * k1, sigma, beta, rho)
        k3 = lorenz_deriv(state + 0.5 * dt * k2, sigma, beta, rho)
        k4 = lorenz_deriv(state + dt * k3, sigma, beta, rho)
        state = state + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        
    return X, X_dot

# Step 2: Library Generator (Polynomials up to 5th order)
def build_library(X, max_degree=5):
    m, n = X.shape
    library_columns = [np.ones((m, 1))]
    
    for degree in range(1, max_degree + 1):
        for combs in combinations_with_replacement(range(n), degree):
            col = np.prod(X[:, combs], axis=1, keepdims=True)
            library_columns.append(col)
            
    Theta = np.hstack(library_columns)
    return Theta

# Step 3: Sparse Regression Solver (Sequential Thresholded Least-Squares)
def sparsify_dynamics(Theta, X_dot, lambda_val):
    n_states = X_dot.shape[1]
    n_basis = Theta.shape[1]
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(10):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0.0
        for ind in range(n_states):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0.0
            
    return Xi

# Step 4: Candidate Extraction
def run_sindy():
    X, X_dot = simulate_lorenz()
    Theta = build_library(X, max_degree=5)
    
    # Tuning lambda for SINDy
    lambda_val = 0.05
    Xi = sparsify_dynamics(Theta, X_dot, lambda_val)
    
    # The basis functions order from build_library:
    # 0: 1
    # 1: x
    # 2: y
    # 3: z
    # We want the coefficient of x in the recovered dx/dt equation (first column of Xi, corresponding to index 1).
    coeff_x = Xi[1, 0]
    return float(coeff_x)

if __name__ == "__main__":
    candidate_result = run_sindy()
    json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))