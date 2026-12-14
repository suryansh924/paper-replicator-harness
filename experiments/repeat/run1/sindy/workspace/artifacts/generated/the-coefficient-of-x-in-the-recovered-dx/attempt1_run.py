import numpy as np
from scipy.integrate import solve_ivp
import json

def lorenz_ode(t, state, sigma, beta, rho):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dydt.__class__(dzdt)] # keeping standard structure

def step1_simulate():
    sigma = 10.0
    beta = 8.0 / 3.0
    rho = 28.0
    x0 = [-8.0, 7.0, 27.0]
    
    t_span = (0.0, 20.0)
    t_eval = np.arange(0.0, 20.0 + 1e-9, 0.01)
    
    sol = solve_ivp(
        lambda t, s: [sigma * (s[1] - s[0]), s[0] * (rho - s[2]) - s[1], s[0] * s[1] - beta * s[2]],
        t_span,
        x0,
        method='RK45',
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-8
    )
    
    X = sol.y.T  # shape (N, 3)
    # Compute analytical derivatives at evaluated points for accuracy matching SINDy setup
    N = X.shape[0]
    X_dot = np.zeros_like(X)
    for i in range(N):
        x, y, z = X[i]
        X_dot[i, 0] = sigma * (y - x)
        X_dot[i, 1] = x * (rho - z) - y
        X_dot[i, 2] = x * y - beta * z
        
    return X, X_dot

def step2_build_library(X):
    N, n_vars = X.shape
    x = X[:, 0]
    y = X[:, 1]
    z = X[:, 2]
    
    library = [np.ones(N)]
    
    # Degree 1
    library.extend([x, y, z])
    
    # Degree 2
    for i in range(n_vars):
        for j in range(i, n_vars):
            library.append(X[:, i] * X[:, j])
            
    # Degree 3
    for i in range(n_vars):
        for j in range(i, n_vars):
            for k in range(j, n_vars):
                library.append(X[:, i] * X[:, j] * X[:, k])
                
    # Degree 4
    for i in range(n_vars):
        for j in range(i, n_vars):
            for k in range(j, n_vars):
                for l in range(k, n_vars):
                    library.append(X[:, i] * X[:, j] * X[:, k] * X[:, l])
                    
    # Degree 5
    for i in range(n_vars):
        for j in range(i, n_vars):
            for k in range(j, n_vars):
                for l in range(k, n_vars):
                    for m in range(l, n_vars):
                        library.append(X[:, i] * X[:, j] * X[:, k] * X[:, l] * X[:, m])
                        
    Theta = np.column_stack(library)
    return Theta

def step3_sparse_regression(Theta, X_dot, lambda_val=0.1, max_iter=10, tol=1e-4):
    n_samples, n_features = Theta.shape
    n_targets = X_dot.shape[1]
    
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for it in range(max_iter):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0
        
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0
            
    return Xi

def main():
    X, X_dot = step1_simulate()
    Theta = step2_build_library(X)
    Xi = step3_sparse_regression(Theta, X_dot)
    
    # Feature order for degree 1:
    # 0: 1
    # 1: x
    # 2: y
    # 3: z
    # We want the coefficient of the linear x term in the equation for \dot{x} (column 0 of Xi)
    candidate_result = float(Xi[1, 0])
    
    json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))

if __name__ == "__main__":
    main()