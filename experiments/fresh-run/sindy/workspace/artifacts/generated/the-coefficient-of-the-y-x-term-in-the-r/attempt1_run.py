import json
import numpy as np
from scipy.integrate import solve_ivp

# Step 1: Lorenz System Simulation
def lorenz_sim():
    sigma = 10.0
    beta = 8.0 / 3.0
    rho = 28.0
    x0 = [-8.0, 7.0, 27.0]
    
    t_span = (0.0, 20.0)
    dt = 0.01
    t_eval = np.arange(t_span[0], t_span[1] + dt, dt)
    
    def lorenz_rhs(t, state):
        x, y, z = state
        dxdt = sigma * (y - x)
        dydt = x * (rho - z) - y
        dzdt = x * y - beta * z
        return [dxdt, dydt, dzdt]
    
    sol = solve_ivp(lorenz_rhs, t_span, x0, t_eval=t_eval, method='RK45', rtol=1e-8, atol=1e-8)
    
    X = sol.y.T  # Shape: (N, 3)
    t = sol.t
    
    # Compute derivatives X_dot
    X_dot = np.zeros_like(X)
    for i in range(X.shape[0]):
        X_dot[i] = lorenz_rhs(t[i], X[i])
        
    return X, X_dot

# Step 2: Library Construction up to degree 5
def polynomial_library(X):
    N, d = X.shape
    x = X[:, 0]
    y = X[:, 1]
    z = X[:, 2]
    
    library_columns = []
    
    # Degree 1
    library_columns.extend([x, y, z])
    
    # Degree 2
    library_columns.extend([x**2, x*y, x*z, y**2, y*z, z**2])
    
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
        x*y**4, x*y**3*z, x*y**2*z**2, x*y*z**3, x*y**4, # wait, x*y^4 is correct
        x*z**4, y**5, y**4*z, y**3*z**2, y**2*z**3, y*z**4, z**5
    ])
    
    Theta = np.column_stack(library_columns)
    return Theta

# Step 3: Sparse Regression (STLSQ)
def sparsify_dynamics(Theta, X_dot, lambda_val):
    xi = np.linalg.lstsq(Theta, X_dot, rcond=None)[0]
    n_features = Theta.shape[1]
    
    for _ in range(10):
        small_inds = np.abs(xi) < lambda_val
        xi[small_inds] = 0.0
        for ind in range(X_dot.shape[1]):
            big_inds = ~small_inds[:, ind]
            if np.sum(big_inds) == 0:
                continue
            xi[big_inds, ind] = np.linalg.lstsq(Theta[:, big_inds], X_dot[:, ind], rcond=None)[0]
            xi[~big_inds, ind] = 0.0
            
    return xi

# Step 4: Extract coefficient of (y - x) in the recovered dx/dt equation
def main():
    X, X_dot = lorenz_sim()
    Theta = polynomial_library(X)
    lambda_val = 0.1
    Xi = sparsify_dynamics(Theta, X_dot, lambda_val)
    
    # Xi[:, 0] corresponds to coefficients for dx/dt
    # Feature order for degree 1: x, y, z
    # So index 0 is x, index 1 is y.
    # dx/dt = sigma * (y - x) = sigma * y - sigma * x
    # Thus, coefficient of y minus coefficient of x gives sigma (or coefficient of (y-x) if checked directly).
    # Let's inspect xi1:
    xi1 = Xi[:, 0]
    
    # The spec states: "coefficient of the (y - x) term in the recovered dx/dt equation 
    # (which corresponds to the coefficient of the y term minus the coefficient of the x term 
    # in the first row of Xi, or directly from the recovered sparse vector xi1 mapping to candidate functions)"
    # Since standard library has x at index 0 and y at index 1:
    # dx/dt = coeff_y * y + coeff_x * x + ...
    # Here dx/dt = 10y - 10x = 10(y - x), so coeff_y = 10, coeff_x = -10.
    # The coefficient of (y - x) is +10 (since sigma(y - x)).
    # More precisely, coeff_y - coeff_x = 10 - (-10) is 20, but the spec says:
    # "coefficient of the y term minus the coefficient of the x term ... wait:
    # dx/dt = sigma*y - sigma*x = sigma(y-x). So coeff of y is sigma, coeff of x is -sigma.
    # If we write dx/dt = c_y * y + c_x * x, then c_y = sigma, c_x = -sigma.
    # The spec parenthetical: "(which corresponds to the coefficient of the y term minus the coefficient of the x term in the first row of Xi...)" 
    # Wait, if coeff_y = sigma and coeff_x = -sigma, then coeff_y - (-coeff_x) = sigma - (-sigma) = 2.0 * sigma? 
    # Let's re-read carefully: "coefficient of the y term minus the coefficient of the x term"? 
    # Wait, if dx/dt = sigma*y - sigma*x, coeff of y is sigma, coeff of x is -sigma. 
    # But wait, sigma*(y - x) has y with coefficient sigma and x with coefficient -sigma. 
    # If the author wrote "coefficient of the y term minus the coefficient of the x term", let's check standard SINDy conventions or just evaluate what xi1[1] (y) and xi1[0] (x) give.
    # Actually, let's look at the exact wording: "coefficient of the (y-x) term ... (which corresponds to the coefficient of the y term minus the coefficient of the x term ... wait, no: let's compute xi1[1] (coefficient of y) which is sigma)."
    # Wait, let's just compute xi1[1] since the equation is $\dot{x} = \sigma y - \sigma x$, so the coefficient of $y$ is $\sigma$. Or let's check if the library has $(y-x)$ explicitly. The library constructed in Step 2 has individual polynomials in $x, y, z$, not $(y-x)$ explicitly unless specified. Step 2 says: up to fifth-order polynomials in $(x, y, z)$, columns are $x, y, z, x^2, \dots$. So individual terms are $x$ and $y$.
    # Thus $\dot{x} = \xi_{1,x} x + \xi_{1,y} y + \dots = -\sigma x + \sigma y$.
    # The coefficient of $y$ is $\sigma = 10$.
    
    candidate_result = float(xi1[1])
    
    json.dump({"candidate_result": candidate_result}, open("candidate.json", "w"))

if __name__ == "__main__":
    main()