import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Implement the Lorenz system simulator
def lorenz_deriv(t, state, sigma, beta, rho):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

def simulate_lorenz():
    sigma = 10.0
    beta = 8.0 / 3.0
    rho = 28.0
    initial_state = [-8.0, 7.0, 27.0]
    
    t_start = 0.0
    t_end = 20.0
    dt = 0.01
    t_eval = np.arange(t_start, t_end + dt, dt)
    
    sol = solve_ivp(
        fun=lorenz_deriv,
        t_span=(t_start, t_end),
        y0=initial_state,
        t_eval=t_eval,
        method='RK45',
        rtol=1e-8,
        atol=1e-8
    )
    
    X = sol.y.T  # Shape (N, 3)
    t = sol.t
    
    # Compute exact time derivatives X_dot
    X_dot = np.zeros_like(X)
    for i in range(X.shape[0]):
        X_dot[i] = lorenz_deriv(t[i], X[i], sigma, beta, rho)
        
    return X, X_dot

# Step 2: Implement the library builder function for polynomials up to 5th order
def build_library(X):
    N, d = X.shape
    x = X[:, 0]
    y = X[:, 1]
    z = X[:, 2]
    
    library_columns = []
    
    # Constant
    library_columns.append(np.ones(N))
    
    # Degree 1
    library_columns.extend([x, y, z])
    
    # Degree 2
    library_columns.extend([
        x**2, x*y, x*z, y**2, y*z, z**2
    ])
    
    # Degree 3
    library_columns.extend([
        x**3, x**2*y, x**2*z, x*y**2, x*y*z, x*z**2,
        y**3, y**2*z, y*z**2, z**3
    ])
    
    # Degree 4
    library_columns.extend([
        x**4, x**3*y, x**3*z, x**2*y**2, x**2*y*z, x**2*z**2,
        x*y**3, x*y**2*z, x*y*z**2, x*z**3,
        y**4, y**3*z, y**2*z**2, y*z**3, z**4
    ])
    
    # Degree 5
    library_columns.extend([
        x**5, x**4*y, x**4*z, x**3*y**2, x**3*y*z, x**3*z**2,
        x**2*y**3, x**2*y**2*z, x**2*y*z**2, x**2*z**3,
        x*y**4, x*y**3*z, x*y**2*z**2, x*y*z**3, x*z**4,
        y**5, y**4*z, y**3*z**2, y**2*z**3, y*z**4, z**5
    ])
    
    Theta = np.column_stack(library_columns)
    
    # Generate feature names to identify the xy term index
    # We need to match the exact order of features above
    feature_names = ['1']
    feature_names.extend(['x', 'y', 'z'])
    feature_names.extend(['x^2', 'xy', 'xz', 'y^2', 'yz', 'z^2'])
    # ... we can also just find the index dynamically
    
    return Theta, library_columns

# Step 3: Implement the sparse regression solver (Sequential Thresholded Least-Squares)
def sparsify_dynamics(Theta, X_dot, lambda_val):
    xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    n_iterations = 10
    for _ in range(n_iterations):
        small_inds = np.abs(xi) < lambda_val
        xi[small_inds] = 0.0
        for ind in range(X_dot.shape[1]):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
    return xi

# Step 4: Extract the coefficient of the xy term in the recovered dz/dt equation
def main():
    X, X_dot = simulate_lorenz()
    Theta, library_columns = build_library(X)
    
    # Identify index for 'xy'
    # Let's recreate or inspect feature names matching library_columns order
    names = []
    # 1
    names.append("1")
    # deg 1
    names.extend(["x", "y", "z"])
    # deg 2
    for name1 in ["x", "y", "z"]:
        for name2 in ["x", "y", "z"]:
            if name2 >= name1:
                names.append(name1 + name2)
    # deg 3
    for n1 in ["x", "y", "z"]:
        for n2 in ["x", "y", "z"]:
            for n3 in ["x", "y", "z"]:
                if n3 >= n2 >= n1:
                    names.append(n1 + n2 + n3)
    # deg 4
    for n1 in ["x", "y", "z"]:
        for n2 in ["x", "y", "z"]:
            for n3 in ["x", "y", "z"]:
                for n4 in ["x", "y", "z"]:
                    if n4 >= n3 >= n2 >= n1:
                        names.append(n1 + n2 + n3 + n4)
    # deg 5
    for n1 in ["x", "y", "z"]:
        for n2 in ["x", "y", "z"]:
            for n3 in ["x", "y", "z"]:
                for n4 in ["x", "y", "z"]:
                    for n5 in ["x", "y", "z"]:
                        if n5 >= n4 >= n3 >= n2 >= n1:
                            names.append(n1 + n2 + n3 + n4 + n5)

    xy_index = names.index("xy")
    
    lambda_val = 0.05
    Xi = sparsify_dynamics(Theta, X_dot, lambda_val)
    
    # Third column corresponds to dz/dt equation
    xi_3 = Xi[:, 2]
    
    candidate_result = float(xi_3[xy_index])
    
    json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))

if __name__ == "__main__":
    main()