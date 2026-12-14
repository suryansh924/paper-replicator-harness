import json
import numpy as np
from scipy.integrate import solve_ivp

def lorenz_system(t, state, sigma, beta, rho):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

def step1_simulate_lorenz():
    sigma, beta, rho = 10.0, 8.0/3.0, 28.0
    x0, y0, z0 = -8.0, 7.0, 27.0
    t_start, t_end = 0.0, 25.0
    dt = 0.001
    t_eval = np.arange(t_start, t_end + dt, dt)
    
    sol = solve_ivp(
        fun=lambda t, s: lorenz_system(t, s, sigma, beta, rho),
        t_span=(t_start, t_end),
        y0=[x0, y0, z0],
        t_eval=t_eval,
        method='RK45',
        rtol=1e-8,
        atol=1e-8
    )
    
    X = sol.y.T  # Shape (m, 3)
    
    # Compute derivative matrix X_dot analytically from states
    X_dot = np.zeros_like(X)
    for i in range(X.shape[0]):
        x, y, z = X[i]
        X_dot[i, 0] = sigma * (y - x)
        X_dot[i, 1] = x * (rho - z) - y
        X_dot[i, 2] = x * y - beta * z
        
    return X, X_dot

def step2_polynomial_library(X):
    m, n = X.shape
    x = X[:, 0]
    y = X[:, 1]
    z = X[:, 2]
    
    # Manually generate polynomial features up to degree 5 for x, y, z without sklearn
    features = [np.ones(m)]
    feature_names = ['1']
    
    # Degree 1
    features.extend([x, y, z])
    feature_names.extend(['x', 'y', 'z'])
    
    # Higher degrees up to 5
    for d in range(2, 6):
        for i in range(d + 1):
            for j in range(d + 1 - i):
                k = d - i - j
                if i + j + k == d:
                    feat = (x**i) * (y**j) * (z**k)
                    features.append(feat)
                    feature_names.append(f"x^{i} y^{j} z^{k}") # naming convention helper
                    
    Theta = np.column_stack(features)
    return Theta, feature_names

def step3_sparse_regression(Theta, X_dot, max_iter=10, threshold=0.1):
    # Sequential Thresholded Least Squares (STLSQ)
    xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(xi) < threshold
        xi[small_inds] = 0
        for ind in range(X_dot.shape[1]):
            big_inds = ~small_inds[:, ind]
            if np.any(big_inds):
                xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
                xi[~big_inds, ind] = 0
            else:
                xi[:, ind] = 0
    return xi

def step4_run_pipeline():
    X, X_dot = step1_simulate_lorenz()
    Theta, feature_names = step2_polynomial_library(X)
    Xi = step3_sparse_regression(Theta, X_dot)
    
    # Identify the index of the 'y' feature in Theta (which is degree 1, x^0 y^1 z^0)
    y_index = feature_names.index('y')
    
    # The first row equation is dx/dt (column 0 of Xi)
    candidate_result = float(Xi[y_index, 0])
    
    return candidate_result

if __name__ == "__main__":
    candidate_result = step4_run_pipeline()
    json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))