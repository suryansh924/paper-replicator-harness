import numpy as np
import scipy.integrate
import json

# Step 1: Implement the Lorenz system ODE simulator
def lorenz(t, state, sigma, beta, rho):
    x, y, z = state
    dxdt = sigma * (y - x)
    dydt = x * (rho - z) - y
    dzdt = x * y - beta * z
    return [dxdt, dydt, dzdt]

sigma = 10.0
beta = 8.0 / 3.0
rho = 28.0
state0 = np.array([-8.0, 7.0, 27.0])

dt = 0.01
t_start = 0.0
t_end = 20.0
t_eval = np.arange(t_start, t_end + dt, dt)

sol = scipy.integrate.solve_ivp(
    fun=lambda t, s: lorenz(t, s, sigma, beta, rho),
    t_span=(t_start, t_end),
    y0=state0,
    t_eval=t_eval,
    method='RK45',
    rtol=1e-10,
    atol=1e-10
)

X_traj = sol.y.T  # shape (m, 3)

# Step 2: Generate time-series snapshot matrices X and dX
X = X_traj
# Compute analytical derivatives using the Lorenz equations evaluated at the states
dX = np.zeros_like(X)
for i in range(X.shape[0]):
    x_val, y_val, z_val = X[i]
    dX[i, 0] = sigma * (y_val - x_val)
    dX[i, 1] = x_val * (rho - z_val) - y_val
    dX[i, 2] = x_val * y_val - beta * z_val

# Step 3: Build the candidate library function matrix Theta(X) up to degree 5
def polynomial_library(X, max_degree=5):
    m, n = X.shape
    x = X[:, 0]
    y = X[:, 1]
    z = X[:, 2]
    
    library = [np.ones(m)]
    
    # Degree 1
    library.extend([x, y, z])
    
    if max_degree >= 2:
        # Degree 2
        library.extend([x**2, x*y, x*z, y**2, y*z, z**2])
        
    if max_degree >= 3:
        # Degree 3
        library.extend([
            x**3, x**2*y, x**2*z, x*y**2, x*y*z, x*z**2,
            y**3, y**2*z, y*z**2, z**3
        ])
        
    if max_degree >= 4:
        # Degree 4
        library.extend([
            x**4, x**3*y, x**3*z, x**2*y**2, x**2*y*z, x**2*z**2,
            x*y**3, x*y**2*z, x*y*z**2, x*z**3,
            y**4, y**3*z, y**2*z**2, y*z**3, z**4
        ])
        
    if max_degree >= 5:
        # Degree 5
        library.extend([
            x**5, x**4*y, x**4*z, x**3*y**2, x**3*y*z, x**3*z**2,
            x**2*y**3, x**2*y**2*z, x**2*y*z**2, x**2*z**3,
            x*y**4, x*y**3*z, x*y**2*z**2, x*y*z**3, x*z**4,
            y**5, y**4*z, y**3*z**2, y**2*z**3, y*z**4, z**5
        ])
        
    return np.column_stack(library)

Theta = polynomial_library(X, max_degree=5)

# Step 4: Implement sparse regression solver (Sequential Thresholded Least-Squares)
def sparsify_dynamics(Theta, dX, lambda_val):
    xi = np.linalg.lstsq(Theta, dX, rcond=None)[0]
    n_features = Theta.shape[1]
    for iter in range(10):
        small_inds = np.abs(xi) < lambda_val
        xi[small_inds] = 0
        for ind in range(dX.shape[1]):
            big_inds = ~small_inds[:, ind]
            if np.any(big_inds):
                xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], dX[:, ind], rcond=None)[0]
                xi[~big_inds, ind] = 0
    return xi

lambda_val = 0.05
Xi = sparsify_dynamics(Theta, dX, lambda_val)

# Step 5: Extract the coefficient corresponding to the z term in the third row equation (dz/dt)
# Let's verify feature indices in the library:
# Index 0: 1
# Index 1: x
# Index 2: y
# Index 3: z
# So z is at index 3. Third row equation is column index 2 in Xi.
lib_features = ['1', 'x', 'y', 'z']  # and so on
z_index = 3
candidate_result = float(Xi[z_index, 2])

json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))