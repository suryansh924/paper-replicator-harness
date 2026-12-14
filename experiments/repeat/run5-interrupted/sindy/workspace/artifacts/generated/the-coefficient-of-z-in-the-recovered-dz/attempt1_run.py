import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Implement the Lorenz system simulator
def lorenz_simulator(sigma=10.0, beta=8.0/3.0, rho=28.0, x0=None, t_span=(0, 20), dt=0.01):
    if x0 is None:
        x0 = np.array([-8.0, 7.0, 27.0])
    
    t_eval = np.arange(t_span[0], t_span[1] + dt / 2.0, dt)
    
    def lorenz_ode(t, xyz):
        x, y, z = xyz
        dxdt = sigma * (y - x)
        dydt = x * (rho - z) - y
        dzdt = x * y - beta * z
        return [dxdt, dydt, dzdt]
    
    sol = solve_ivp(lorenz_ode, t_span, x0, t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-10)
    
    X = sol.y.T  # shape (m, 3)
    # Compute derivative matrix X_dot using the equations of motion directly or finite differences
    # Using equations directly ensures high accuracy consistent with the simulation
    X_dot = np.zeros_like(X)
    for i in range(X.shape[0]):
        x, y, z = X[i]
        X_dot[i, 0] = sigma * (y - x)
        X_dot[i, 1] = x * (rho - z) - y
        X_dot[i, 2] = x * y - beta * z
        
    return X, X_dot

# Step 2: Implement the library generator function for polynomial terms up to 5th order
def polynomial_library(X, max_degree=5):
    m, n = X.shape
    # Count total features for polynomial up to max_degree
    # For n=3 variables, number of features up degree d is given by comb(n + d, d)
    from itertools import combinations_with_replacement
    
    library_columns = []
    feature_names = []
    
    for degree in range(1, max_degree + 1):
        for combo in combinations_with_replacement(range(n), degree):
            # combo is a tuple of variable indices, e.g., (0, 1, 1) means x * y^2
            col = np.ones(m)
            for idx in combo:
                col *= X[:, idx]
            library_columns.append(col)
            
    Theta = np.column_stack(library_columns)
    return Theta, feature_names

# Step 3: Implement the sparse regression solver (sequential thresholded least-squares)
def sparsify_dynamics(Theta, X_dot, lambda_val=0.05, max_iter=10, tol=1e-4):
    n_samples, n_features = Theta.shape
    n_targets = X_dot.shape[1]
    
    # Initial least-squares solution
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for it in range(max_iter):
        small_inds = np.abs(Xi) < lambda_val
        Xi[small_inds] = 0
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            # Re-estimate on active features
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0
            
    return Xi

# Step 4: Extract and write out the coefficient of the z term in the recovered dz/dt equation
def main():
    # Step 1 execution
    X, X_dot = lorenz_simulator()
    
    # Step 2 execution
    Theta, _ = polynomial_library(X, max_degree=5)
    
    # Step 3 execution
    # Determine feature index corresponding to 'z'
    # Variables are ordered as x, y, z for degree 1
    # Degree 1 features: x (idx 0), y (idx 1), z (idx 2)
    Xi = sparsify_dynamics(Theta, X_dot, lambda_val=0.1)
    
    # Find index of 'z' in Theta. 
    # Let's rebuild/inspect the exact column order of polynomial_library up to degree 5:
    # Degree 1: x, y, z -> indices 0, 1, 2
    z_idx = 2  # since 'z' is the third linear feature
    
    # dz/dt is the 3rd target equation (index 2)
    candidate_result = float(Xi[z_idx, 2])
    
    json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))

if __name__ == "__main__":
    main()