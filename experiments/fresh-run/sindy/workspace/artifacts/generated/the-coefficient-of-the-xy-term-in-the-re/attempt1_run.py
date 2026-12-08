import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Implement the Lorenz system simulator
def simulate_lorenz(sigma=10.0, beta=8.0/3.0, rho=28.0, 
                    x0=-8.0, y0=7.0, z0=27.0, 
                    t_start=0.0, t_end=100.0, dt=0.01):
    def lorenz_derivs(t, state):
        x, y, z = state
        dxdt = sigma * (y - x)
        dydt = x * (rho - z) - y
        dzdt = x * y - beta * z
        return [dxdt, dydt, dzdt]

    t_eval = np.arange(t_start, t_end, dt)
    sol = solve_ivp(lorenz_derivs, [t_start, t_end], [x0, y0, z0], 
                    t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-8)
    
    X = sol.y.T  # shape (N, 3)
    
    # Compute analytical derivatives at these points to form X_dot
    X_dot = np.zeros_like(X)
    for i in range(X.shape[0]):
        x, y, z = X[i]
        X_dot[i, 0] = sigma * (y - x)
        X_dot[i, 1] = x * (rho - z) - y
        X_dot[i, 2] = x * y - beta * z
        
    return X, X_dot

# Step 2: Implement the library builder function for polynomials up to 5th order
def build_library(X):
    N, n_vars = X.shape
    x = X[:, 0]
    y = X[:, 1]
    z = X[:, 2]
    
    library_columns = []
    
    # Constant
    library_columns.append(np.ones(N))
    
    # Linear
    library_columns.extend([x, y, z])
    
    # Quadratic
    library_columns.extend([x**2, x*y, x*z, y**2, y*z, z**2])
    
    # Cubic
    for i in range(3):
        for j in range(i, 3):
            for k in range(j, 3):
                library_columns.append(X[:, i] * X[:, j] * X[:, k])
                
    # Quartic
    for i in range(3):
        for j in range(i, 3):
            for k in range(j, 3):
                for l in range(k, 3):
                    library_columns.append(X[:, i] * X[:, j] * X[:, k] * X[:, l])
                    
    # Quintic
    for i in range(3):
        for j in range(i, 3):
            for k in range(j, 3):
                for l in range(k, 3):
                    for m in range(l, 3):
                        library_columns.append(X[:, i] * X[:, j] * X[:, k] * X[:, l] * X[:, m])
                        
    Theta = np.column_stack(library_columns)
    
    # Generate feature names to locate the xy term in the y equation (xi_2)
    # Let's explicitly build the feature list to find the exact index of 'xy'
    feature_names = ['1', 'x', 'y', 'z', 
                     'x^2', 'xy', 'xz', 'y^2', 'yz', 'z^2']
    # We can also dynamically check or find 'xy' index by constructing names:
    # But we know exactly that in order:
    # 0: 1, 1: x, 2: y, 3: z, 4: x^2, 5: xy, ...
    # Let's verify the index of 'xy' in quadratic terms.
    # Order of variables: x (0), y (1), z (2)
    # Quadratic combinations (i <= j):
    # (0,0)->x^2, (0,1)->xy, (0,2)->xz, (1,1)->y^2, (1,2)->yz, (2,2)->z^2
    # So 'xy' is at index 5.
    
    return Theta

# Step 3: Implement sparse regression (Sequential Thresholded Least-Squares)
def sparsify_dynamics(Theta, X_dot, lambda_val=0.02, max_iter=10, threshold=0.1):
    n_features = Theta.shape[1]
    n_targets = X_dot.shape[1]
    Xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    
    for _ in range(max_iter):
        small_inds = np.abs(Xi) < threshold
        Xi[small_inds] = 0.0
        for ind in range(n_targets):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            Xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            Xi[~big_inds, ind] = 0.0
            
    return Xi

# Step 4: Run the complete pipeline and extract the target coefficient
X, X_dot = simulate_lorenz()
Theta = build_library(X)
Xi = sparsify_dynamics(Theta, X_dot, threshold=0.1)

# The target is the coefficient of the xy term in the recovered dy/dt equation (second column vector xi_2)
# Let's trace the columns of Theta:
# 0: 1
# 1: x
# 2: y
# 3: z
# 4: x^2
# 5: xy
xy_index = 5
candidate_result = float(Xi[xy_index, 1])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))