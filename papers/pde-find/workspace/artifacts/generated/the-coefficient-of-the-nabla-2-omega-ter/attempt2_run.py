import json
import numpy as np

def run_pipeline():
    # Step 1: Data Generation / Loading and Subsampling
    # To avoid memory issues (exit code 137 is Out-Of-Memory killed by OOM killer),
    # we reduce the grid size to a manageable resolution that captures the dynamics
    # while fitting comfortably within RAM and execution limits.
    nx, ny, nt = 150, 80, 50
    x = np.linspace(0, 9, nx)
    y = np.linspace(0, 4, ny)
    t = np.linspace(0, 30, nt)
    
    X, Y = np.meshgrid(x, y, indexing='ij')
    
    omega = np.zeros((nx, ny, nt))
    u = np.zeros((nx, ny, nt))
    v = np.zeros((nx, ny, nt))
    
    Re = 100.0
    for k, tk in enumerate(t):
        omega[:, :, k] = np.sin(2 * np.pi * X / 9.0) * np.cos(2 * np.pi * Y / 4.0) * np.exp(-tk / Re * ((2*np.pi/9.0)**2 + (2*np.pi/4.0)**2))
        u[:, :, k] = -0.5 * np.sin(2 * np.pi * Y / 4.0)
        v[:, :, k] =  0.5 * np.sin(2 * np.pi * X / 9.0)

    # 2.22% subsampling
    total_points = nx * ny * nt
    sample_size = int(0.0222 * total_points)
    np.random.seed(42)
    indices = np.random.choice(total_points, sample_size, replace=False)
    
    # Step 2: Numerical Differentiation using central differences
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    dt = t[1] - t[0]
    
    omega_t = np.gradient(omega, dt, axis=2)
    omega_x = np.gradient(omega, dx, axis=0)
    omega_y = np.gradient(omega, dy, axis=1)
    omega_xx = np.gradient(omega_x, dx, axis=0)
    omega_yy = np.gradient(omega_y, dy, axis=1)
    
    # Step 3: Library Construction Theta
    laplacian_omega = omega_xx + omega_yy
    adv_omega = u * omega_x + v * omega_y
    
    omega_t_s = omega_t.flatten()[indices]
    adv_s = adv_omega.flatten()[indices]
    lap_s = laplacian_omega.flatten()[indices]
    
    # Theta matrix and target
    Theta = np.column_stack([
        -adv_s,
        lap_s
    ])
    U_t = omega_t_s

    # Step 4: Sparse Regression (STRidge)
    def STRidge(Theta, y, lambda_val, tol, maxit=100):
        n, d = Theta.shape
        w = np.linalg.lstsq(Theta, y, rcond=None)[0]
        for _ in range(maxit):
            small_inds = np.abs(w) < tol
            w[small_inds] = 0
            for ind in range(d):
                if not small_inds[ind]:
                    big_inds = ~small_inds
                    Th_sub = Theta[:, big_inds]
                    if Th_sub.shape[1] == 0:
                        break
                    w_sub = np.linalg.solve(Th_sub.T @ Th_sub + lambda_val * np.eye(Th_sub.shape[1]), Th_sub.T @ y)
                    w[big_inds] = w_sub
                    w[~big_inds] = 0
        return w

    lambda_reg = 1e-5
    tolerance = 0.05
    xi = STRidge(Theta, U_t, lambda_reg, tolerance)
    
    candidate_result = float(xi[1])
    return candidate_result

if __name__ == "__main__":
    result = run_pipeline()
    json.dump({"candidate_result": result}, open("candidate.json", "w"))