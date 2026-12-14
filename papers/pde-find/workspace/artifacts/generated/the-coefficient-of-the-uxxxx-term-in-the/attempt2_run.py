import json
import numpy as np
from scipy.integrate import solve_ivp

def run():
    # Step 1: Simulate Kuramoto-Sivashinsky space-time dataset
    L = 100.0
    n = 1024
    x = np.linspace(0, L, n, endpoint=False)
    dx = L / n
    
    t_start = 0.0
    t_end = 100.0
    m = 251
    t_eval = np.linspace(t_start, t_end, m)
    
    # Initial condition: u(x, 0) = cos(2pi x / L) + 0.1 * sin(4pi x / L)
    u0 = np.cos(2.0 * np.pi * x / L) + 0.1 * np.sin(4.0 * np.pi * x / L)

    # Fourier spectral setup for KS equation simulation
    # u_t = -u u_x - u_{xx} - u_{xxxx}
    k = 2.0 * np.pi * np.fft.fftfreq(n, d=dx)
    
    def ks_rhs(t, u):
        u_hat = np.fft.fft(u)
        ux_hat = 1j * k * u_hat
        uxx_hat = -k**2 * u_hat
        uxxxx_hat = k**4 * u_hat
        
        ux = np.real(np.fft.ifft(ux_hat))
        uxx = np.real(np.fft.ifft(uxx_hat))
        
        nonlinear_hat = np.fft.fft(u * ux)
        
        du_hat = -nonlinear_hat - uxx_hat - uxxxx_hat
        return np.real(np.fft.ifft(du_hat))

    sol = solve_ivp(ks_rhs, [t_start, t_end], u0, t_eval=t_eval, method='RK45', rtol=1e-6, atol=1e-6)
    U = sol.y.T  # shape (m, n) -> time along axis 0, space along axis 1
    
    # Step 2: Compute numerical time derivative U_t and spatial derivatives using Fourier spectral differentiation
    U_t = np.zeros_like(U)
    U_x = np.zeros_like(U)
    U_xx = np.zeros_like(U)
    U_xxx = np.zeros_like(U)
    U_xxxx = np.zeros_like(U)
    
    for i in range(m):
        u = U[i, :]
        u_hat = np.fft.fft(u)
        
        U_t[i, :] = ks_rhs(t_eval[i], u)
        U_x[i, :] = np.real(np.fft.ifft(1j * k * u_hat))
        U_xx[i, :] = np.real(np.fft.ifft(-k**2 * u_hat))
        U_xxx[i, :] = np.real(np.fft.ifft(-1j * k**3 * u_hat))
        U_xxxx[i, :] = np.real(np.fft.ifft(k**4 * u_hat))

    # Reshape derivatives and data to column vectors for regression
    U_flat = U.reshape(-1, 1)
    Ut_flat = U_t.reshape(-1, 1)
    Ux_flat = U_x.reshape(-1, 1)
    Uxx_flat = U_xx.reshape(-1, 1)
    Uxxx_flat = U_xxx.reshape(-1, 1)
    Uxxxx_flat = U_xxxx.reshape(-1, 1)
    
    UUx_flat = (U * U_x).reshape(-1, 1)
    UUxx_flat = (U * U_xx).reshape(-1, 1)

    # Step 3: Construct the candidate library matrix Theta(U)
    ones = np.ones_like(U_flat)
    Theta = np.hstack([
        ones,
        U_flat,
        Ux_flat,
        Uxx_flat,
        Uxxx_flat,
        Uxxxx_flat,
        UUx_flat,
        UUxx_flat,
        U_flat**2,
        U_flat * Uxxx_flat
    ])

    # Step 4: Execute STRidge regression algorithm (Algorithm 1)
    def STRidge(Theta, y, lam, tol, maxit):
        n_features = Theta.shape[1]
        xi = np.linalg.lstsq(Theta.T @ Theta + lam * np.eye(n_features), Theta.T @ y, rcond=None)[0]
        
        for _ in range(maxit):
            bigcoeffs = np.where(np.abs(xi) > tol)[0]
            if len(bigcoeffs) == 0:
                break
            xi_new = np.zeros_like(xi)
            Theta_sub = Theta[:, bigcoeffs]
            xi_sub = np.linalg.lstsq(Theta_sub.T @ Theta_sub + lam * np.eye(len(bigcoeffs)), Theta_sub.T @ y, rcond=None)[0]
            xi_new[bigcoeffs] = xi_sub.flatten()
            xi = xi_new
            
        return xi

    lam = 1.0
    tol = 0.1
    iters = 10
    
    xi = STRidge(Theta, Ut_flat, lam, tol, iters)
    
    # Step 5: Extract and output the recovered numerical coefficient corresponding to the u_{xxxx} term
    # Index 5 corresponds to u_xxxx in our Theta construction.
    coeff_uxxxx = float(xi[5])
    
    json.dump({"candidate_result": coeff_uxxxx}, open("candidate.json", "w"))

if __name__ == "__main__":
    run()